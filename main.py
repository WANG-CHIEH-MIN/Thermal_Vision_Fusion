import os
import cv2
import time
import numpy as np
import threading
import serial
import json
from rknnlite.api import RKNNLite

# ================= 參數設定區 =================
RKNN_MODEL = 'yolov4_tiny_viaqua.rknn'
VIDEO_PATH = '/dev/video-camera0'  
IMG_SIZE = 512
CONF_THRESH = 0.5
NMS_THRESH = 0.3
PROCESS_EVERY_N_FRAMES = 2

# --- 熱成像設定 ---
COM_PORT = '/dev/ttyACM0'
BAUD_RATE = 115200
ALARM_TEMP_THRESH = 50.0      # (黃轉紅) 視覺與溫度重疊的報警門檻
THERMAL_ONLY_THRESH = 70.0    # (純熱感) 視覺沒抓到時的強制報警門檻

# --- 雙鏡頭有效重疊視野 (ROI) 裁切範圍 ---
ROI_X_MIN, ROI_X_MAX = 605, 1280
ROI_Y_MIN, ROI_Y_MAX = 550, 1055
# ==============================================

ANCHORS = [(18, 31), (41, 75), (59, 189), (120, 114), (128, 273), (245, 337)]
MASKS = [[3, 4, 5], [0, 1, 2]]
MAX_LIFE = 5  
MAX_AREA_RATIO = 1.0  
EXPAND_RATIO = 0.0    
_CACHE = {}

# ================= 背景熱成像執行緒 =================
LATEST_THERMAL_MAT = np.zeros((62, 80), dtype=np.float32)
THERMAL_RUNNING = True

def thermal_worker():
    global LATEST_THERMAL_MAT, THERMAL_RUNNING
    try:
        ser = serial.Serial(COM_PORT, BAUD_RATE, timeout=2)
        print(f"--> 熱成像感測器 ({COM_PORT}) 背景讀取啟動...")
        while THERMAL_RUNNING:
            ser.write(b'#000')
            data = ser.read(10248)
            if len(data) == 10248:
                raw_pixels = data[328:328+9920]
                pixel_array = np.frombuffer(raw_pixels, dtype=np.uint8).reshape(-1, 2)
                temps = ((pixel_array[:, 0].astype(np.float32) * 256 + pixel_array[:, 1].astype(np.float32) - 2731) / 10.0) - 10.0
                LATEST_THERMAL_MAT = temps.reshape(62, 80)
            ser.reset_input_buffer()
    except Exception as e:
        print(f"熱成像讀取錯誤: {e}")
    finally:
        if 'ser' in locals() and ser.is_open:
            ser.close()

# ================= 原有 RKNN 輔助函式 =================
def sigmoid(x): return 1 / (1 + np.exp(-x))
def xywh2xyxy(x):
    y = np.copy(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y

def nms_boxes(boxes, scores, iou_threshold):
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= iou_threshold)[0]
        order = order[inds + 1]
    return keep

def post_process_yolov4_tiny(outputs, img_w, img_h):
    boxes, scores = [], []
    for i, out in enumerate(outputs):
        if out.shape[1] == 18:
            out = np.transpose(out, (0, 2, 3, 1))
            
        grid_h, grid_w = out.shape[1], out.shape[2]
        cache_key = (grid_h, grid_w)
        
        if cache_key not in _CACHE:
            _CACHE[cache_key] = {
                'stride': IMG_SIZE / grid_w,
                'anchors': [ANCHORS[m] for m in MASKS[i]],
                'grid_x': np.meshgrid(np.arange(grid_w), np.arange(grid_h))[0],
                'grid_y': np.meshgrid(np.arange(grid_w), np.arange(grid_h))[1]
            }
            
        c_stride = _CACHE[cache_key]['stride']
        c_anchors = _CACHE[cache_key]['anchors']
        c_grid_x = _CACHE[cache_key]['grid_x']
        c_grid_y = _CACHE[cache_key]['grid_y']
        
        prediction = out.reshape((grid_h, grid_w, 3, 6))
        pred_xy = sigmoid(prediction[..., :2])
        pred_wh = np.exp(prediction[..., 2:4])
        pred_conf = sigmoid(prediction[..., 4:5])
        pred_cls = sigmoid(prediction[..., 5:6])
        
        for a_idx, anchor in enumerate(c_anchors):
            box_x = (pred_xy[..., a_idx, 0] + c_grid_x) * c_stride
            box_y = (pred_xy[..., a_idx, 1] + c_grid_y) * c_stride
            box_w = pred_wh[..., a_idx, 0] * anchor[0]
            box_h = pred_wh[..., a_idx, 1] * anchor[1]
            score = pred_conf[..., a_idx, 0] * pred_cls[..., a_idx, 0]
            
            mask = score > CONF_THRESH
            if np.sum(mask) > 0:
                valid_scores = score[mask]
                valid_x, valid_y = box_x[mask], box_y[mask]
                valid_w, valid_h = box_w[mask], box_h[mask]
                
                for v_idx in range(len(valid_scores)):
                    rx = valid_x[v_idx] / IMG_SIZE * img_w
                    ry = valid_y[v_idx] / IMG_SIZE * img_h
                    rw = valid_w[v_idx] / IMG_SIZE * img_w
                    rh = valid_h[v_idx] / IMG_SIZE * img_h
                    boxes.append([rx, ry, rw, rh])
                    scores.append(valid_scores[v_idx])
                    
    if len(boxes) == 0: return [], []
    boxes = xywh2xyxy(np.array(boxes))
    keep_idx = nms_boxes(boxes, np.array(scores), NMS_THRESH)
    final_boxes = [boxes[idx].astype(int).tolist() for idx in keep_idx]
    final_scores = [float(scores[idx]) for idx in keep_idx]
    return final_boxes, final_scores

# ================= 主程式 =================
def main():
    global THERMAL_RUNNING, LATEST_THERMAL_MAT
    
    t_thread = threading.Thread(target=thermal_worker)
    t_thread.start()

    record_data = []   
    print("--> 正在初始化 RKNN 引擎...")
    rknn = RKNNLite(verbose=False)
    if rknn.load_rknn(RKNN_MODEL) != 0: return
    if rknn.init_runtime() != 0: return

    cap = cv2.VideoCapture(VIDEO_PATH, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    ret, frame = cap.read()
    if not ret:
        print("錯誤：無法從攝影機讀取畫面！請檢查鏡頭是否被佔用。")
        THERMAL_RUNNING = False
        t_thread.join()
        rknn.release()
        return

    frame = frame[ROI_Y_MIN:ROI_Y_MAX, ROI_X_MIN:ROI_X_MAX]
    height, width = frame.shape[:2]
    frame_area = width * height 
    
    fps_video = cap.get(cv2.CAP_PROP_FPS)
    if not fps_video or fps_video <= 0: fps_video = 30.0
    
    os.makedirs('results', exist_ok=True)
    file_idx = 1
    while True:
        OUTPUT_PATH = f'results/final{file_idx:02d}.mp4'
        JSON_PATH = f'results/final{file_idx:02d}_data.json'
        if not os.path.exists(OUTPUT_PATH) and not os.path.exists(JSON_PATH):
            break
        file_idx += 1
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps_video, (width, height))

    print("\n=======================================================")
    print(f"成功裁切有效視野！開始推論... 解析度: {width}x{height} @ {fps_video} FPS")
    print("=======================================================\n")

    frame_count = 0
    tracked_box = None
    tracked_score = 0.0
    life_counter = 0
    start_time = time.time()
    last_alarm_time = 0 

    cv2.namedWindow('Fusion Real-time Test', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Fusion Real-time Test', 800, 600)

    try:
        while True:
            ret, frame = cap.read()
            if not ret: break  
                
            frame = frame[ROI_Y_MIN:ROI_Y_MAX, ROI_X_MIN:ROI_X_MAX]
            frame_count += 1

            if frame_count % PROCESS_EVERY_N_FRAMES == 0:
                img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                outputs = rknn.inference(inputs=[np.expand_dims(img, 0)], data_format='nhwc')
                raw_boxes, raw_scores = post_process_yolov4_tiny(outputs, width, height)
                
                valid_detections = []
                for idx in range(len(raw_boxes)):
                    box = raw_boxes[idx]
                    score = raw_scores[idx]
                    if (box[2]-box[0])*(box[3]-box[1]) < (frame_area * MAX_AREA_RATIO):
                        valid_detections.append((box, score))
                        
                if valid_detections:
                    tracked_box = valid_detections[0][0]
                    tracked_score = valid_detections[0][1] 
                    life_counter = MAX_LIFE  
                else:
                    if life_counter > 0: life_counter -= 1
                    else: 
                        tracked_box = None
                        tracked_score = 0.0 

            # =================【交集碰撞融合法】=================
            global_max_temp = np.max(LATEST_THERMAL_MAT)
            thermal_box = None
            
            # 1. 只要溫度大於 40 度，永遠先算出「完美補償後的純熱感框」
            if global_max_temp >= ALARM_TEMP_THRESH:
                hot_y, hot_x = np.where(LATEST_THERMAL_MAT >= ALARM_TEMP_THRESH)
                if len(hot_x) > 0:
                    ir_min_x, ir_max_x = np.min(hot_x), np.max(hot_x)
                    ir_min_y, ir_max_y = np.min(hot_y), np.max(hot_y)
                    
                    ratio_w = width / 80.0
                    ratio_h = height / 62.0
                    
                    orig_x1 = ir_min_x * ratio_w
                    orig_y1 = ir_min_y * ratio_h
                    orig_x2 = (ir_max_x + 1) * ratio_w
                    orig_y2 = (ir_max_y + 1) * ratio_h
                    
                    center_x = (orig_x1 + orig_x2) / 2
                    center_y = (orig_y1 + orig_y2) / 2
                    orig_w = orig_x2 - orig_x1
                    orig_h = orig_y2 - orig_y1
                    
                    scale = 1.5
                    Y_SHIFT = -60

                    new_w = orig_w * scale
                    new_h = orig_h * scale
                    shifted_center_y = center_y + Y_SHIFT
                    
                    tx1 = max(0, int(center_x - new_w / 2))
                    tx2 = min(width, int(center_x + new_w / 2))
                    ty1 = max(0, int(shifted_center_y - new_h / 2))
                    ty2 = min(height, int(shifted_center_y + new_h / 2))
                    
                    thermal_box = [tx1, ty1, tx2, ty2]

            # 2. 判斷邏輯
            if tracked_box is not None:
                # 取得視覺框 (維持 100% 原始大小)
                x1, y1, x2, y2 = tracked_box
                draw_x1 = max(0, int(x1))
                draw_y1 = max(0, int(y1))
                draw_x2 = min(width, int(x2))
                draw_y2 = min(height, int(y2))
                
                box_color = (0, 255, 255) # 預設黃色
                status_text = f"Vis:{tracked_score:.2f} (Temp Wait)" 
                final_temp = 0.0

                # 檢查視覺框是否與熱感框發生「碰撞 (Overlap)」
                is_overlapping = False
                if thermal_box is not None:
                    tx1, ty1, tx2, ty2 = thermal_box
                    # 矩形碰撞檢測公式 (只要沒有完全錯開，就是有重疊)
                    if not (draw_x2 < tx1 or draw_x1 > tx2 or draw_y2 < ty1 or draw_y1 > ty2):
                        is_overlapping = True

                if is_overlapping:
                    # 成功重疊！代表火苗發出了高溫
                    box_color = (0, 0, 255) 
                    final_temp = global_max_temp
                    status_text = f"ALARM! Vis:{tracked_score:.2f} | {final_temp:.1f}C"
                    current_time = time.time()
                    if current_time - last_alarm_time > 0.5:
                        print(f"\033[1;31m\a[ALARM] 視覺與熱感框重疊確認！高溫警報：{final_temp:.1f}°C\033[0m")
                        last_alarm_time = current_time
                else:
                    # 沒有重疊，抓取單純對應位置的溫度供參考顯示
                    ir_x1 = int(draw_x1 * (80.0 / width))
                    ir_y1 = int(draw_y1 * (62.0 / height))
                    ir_x2 = int(draw_x2 * (80.0 / width))
                    ir_y2 = int(draw_y2 * (62.0 / height))
                    ir_x1, ir_x2 = max(0, min(79, ir_x1)), max(0, min(79, ir_x2))
                    ir_y1, ir_y2 = max(0, min(61, ir_y1)), max(0, min(61, ir_y2))
                    if ir_x2 > ir_x1 and ir_y2 > ir_y1:
                        final_temp = np.max(LATEST_THERMAL_MAT[ir_y1:ir_y2, ir_x1:ir_x2])
                    status_text = f"Vis:{tracked_score:.2f} | {final_temp:.1f}C"
                        
                cv2.rectangle(frame, (draw_x1, draw_y1), (draw_x2, draw_y2), box_color, 2)
                cv2.putText(frame, status_text, (draw_x1, draw_y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)
                record_data.append({"frame": frame_count, "box": [draw_x1, draw_y1, draw_x2, draw_y2], "temp": float(final_temp)})
                
                # 如果視覺有抓到火(黃框)，但溫度沒有重疊，且這時全場有超過 50 度的熱源
                # 依然把純熱框畫出來，讓你一眼看出「為什麼沒重疊」
                if not is_overlapping and thermal_box is not None and global_max_temp >= THERMAL_ONLY_THRESH:
                    tx1, ty1, tx2, ty2 = thermal_box
                    cv2.rectangle(frame, (tx1, ty1), (tx2, ty2), (0, 0, 255), 2)
                    cv2.putText(frame, f"THERMAL: {global_max_temp:.1f}C", (tx1, ty1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    
            else:
                # YOLO 完全沒抓到東西 (純熱感判斷)
                if thermal_box is not None and global_max_temp >= THERMAL_ONLY_THRESH:
                    tx1, ty1, tx2, ty2 = thermal_box
                    cv2.rectangle(frame, (tx1, ty1), (tx2, ty2), (0, 0, 255), 2)
                    cv2.putText(frame, f"THERMAL ALARM: {global_max_temp:.1f}C", (tx1, ty1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    
                    current_time = time.time()
                    if current_time - last_alarm_time > 0.5:
                        print(f"\033[1;31m\a[ALARM] 視覺漏報救援！純溫度異常警報：{global_max_temp:.1f}°C\033[0m")
                        last_alarm_time = current_time
                    
                    record_data.append({"frame": frame_count, "box": [tx1, ty1, tx2, ty2], "temp": float(global_max_temp)})
                else:
                    record_data.append({"frame": frame_count, "box": None, "temp": None})
            # ======================================================================

            # --- 存檔與顯示 ---
            out.write(frame)
            if frame_count % 30 == 0: print(f"已處理 {frame_count:04d} 幀...")
            
            try:
                cv2.imshow('Fusion Real-time Test', frame)
                if cv2.waitKey(30) & 0xFF == ord('q'): 
                    print("收到 'q' 按鍵，準備結束程式...")
                    break
            except Exception:
                pass

    except KeyboardInterrupt:
        print("收到 Ctrl+C 中斷指令！正在安全存檔並關閉系統，請稍候...")

    finally:
        THERMAL_RUNNING = False
        t_thread.join()
        
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time if total_time > 0 else 0

        cap.release()
        out.release() 
        rknn.release()

        with open(JSON_PATH, "w") as f: json.dump(record_data, f)
        print(f"\n=========================================")
        print(f"測試安全結束！")
        print(f"影片儲存至: {OUTPUT_PATH}")
        print(f"數據儲存至: {JSON_PATH}")
        print(f"總耗時: {total_time:.2f} 秒 | 平均 FPS: {avg_fps:.2f}")
        print("=========================================")

if __name__ == '__main__':
    main()
