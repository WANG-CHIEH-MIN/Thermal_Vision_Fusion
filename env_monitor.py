import cv2
import numpy as np
import threading
import serial
import time

# ================= 參數設定 =================
COM_PORT = '/dev/ttyACM0'
BAUD_RATE = 115200
VIDEO_PATH = '/dev/video-camera0'

LATEST_THERMAL_MAT = np.zeros((62, 80), dtype=np.float32)
THERMAL_RUNNING = True

def thermal_worker():
    global LATEST_THERMAL_MAT, THERMAL_RUNNING
    try:
        ser = serial.Serial(COM_PORT, BAUD_RATE, timeout=2)
        print("--> 熱成像感測器連線成功，開始監測環境溫度...")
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
        print(f"IR Error: {e}")
    finally:
        if 'ser' in locals() and ser.is_open: ser.close()

def main():
    global THERMAL_RUNNING
    t_thread = threading.Thread(target=thermal_worker)
    t_thread.start()

    cap = cv2.VideoCapture(VIDEO_PATH, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    print("\n=======================================================")
    print("戶外環境監測啟動！按 'q' 或 'Ctrl+C' 結束。")
    print("=======================================================\n")

    last_print_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret: break

            # 縮小 RGB 畫面以便於預覽 (不影響真實推論，只做觀測用)
            preview_frame = cv2.resize(frame, (960, 540))

            # --- 計算環境溫度指標 ---
            current_mat = LATEST_THERMAL_MAT.copy()
            ambient_temp = np.median(current_mat)  # 中位數代表真實背景環境溫度
            max_temp = np.max(current_mat)         # 尋找畫面中的異常熱源
            
            # 每 1 秒在終端機輸出一次，方便純 SSH 盲測時觀察
            current_time = time.time()
            if current_time - last_print_time >= 1.0:
                print(f"[環境觀測] 背景溫度(中位數): {ambient_temp:.1f}°C | 畫面最高溫: {max_temp:.1f}°C")
                last_print_time = current_time

            # --- 生成熱力圖 (可視化) ---
            norm_img = cv2.normalize(current_mat, None, 0, 255, cv2.NORM_MINMAX)
            heatmap = cv2.applyColorMap(np.uint8(norm_img), cv2.COLORMAP_JET)
            heatmap_resized = cv2.resize(heatmap, (640, 480), interpolation=cv2.INTER_NEAREST)
            
            # 若最高溫超過 45 度，畫個準星
            if max_temp > 45.0:
                min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(current_mat)
                mapped_x = int(max_loc[0] * (640 / 80))
                mapped_y = int(max_loc[1] * (480 / 62))
                cv2.drawMarker(heatmap_resized, (mapped_x, mapped_y), (255, 255, 255), cv2.MARKER_CROSS, 20, 2)

            # 嘗試顯示畫面 (若純 SSH 無 X11 則忽略)
            try:
                cv2.imshow('RGB Preview', preview_frame)
                cv2.imshow('Thermal Heatmap', heatmap_resized)
                if cv2.waitKey(30) & 0xFF == ord('q'): break
            except Exception:
                pass 

    except KeyboardInterrupt:
        print("\n收到中止指令！")
    finally:
        THERMAL_RUNNING = False
        t_thread.join()
        cap.release()
        cv2.destroyAllWindows()
        print("觀測結束。")

if __name__ == '__main__':
    main()