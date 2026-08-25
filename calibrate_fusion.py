import cv2
import numpy as np
import threading
import serial
import time

# ================= 參數設定區 =================
COM_PORT = '/dev/ttyACM0'
BAUD_RATE = 115200

latest_ir_max_loc = (0, 0)
latest_ir_max_temp = 0.0
latest_thermal_display = None # 用來存放熱力圖影像
running = True

# ================= 熱成像背景讀取與熱力圖生成 =================
def thermal_worker():
    global latest_ir_max_loc, latest_ir_max_temp, latest_thermal_display, running
    try:
        ser = serial.Serial(COM_PORT, BAUD_RATE, timeout=2)
        print("--> 熱成像感測器連線成功，準備抓取熱點...")
        while running:
            ser.write(b'#000')
            data = ser.read(10248)
            if len(data) == 10248:
                raw_pixels = data[328:328+9920]
                pixel_array = np.frombuffer(raw_pixels, dtype=np.uint8).reshape(-1, 2)
                temps = ((pixel_array[:, 0].astype(np.float32) * 256 + pixel_array[:, 1].astype(np.float32) - 2731) / 10.0) - 10.0
                thermal_mat = temps.reshape(62, 80)
                
                # 找出最高溫
                min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(thermal_mat)
                latest_ir_max_temp = max_val
                latest_ir_max_loc = max_loc 
                
                # --- 生成視覺化熱力圖 ---
                # 將溫度正規化到 0-255 以便顯示影像
                norm_img = cv2.normalize(thermal_mat, None, 0, 255, cv2.NORM_MINMAX)
                norm_img = np.uint8(norm_img)
                # 套用 JET 彩色濾鏡 (冷色為藍，熱色為紅)
                heatmap = cv2.applyColorMap(norm_img, cv2.COLORMAP_JET)
                # 畫出最高溫的白色十字準星
                cv2.drawMarker(heatmap, max_loc, (255, 255, 255), cv2.MARKER_CROSS, 5, 1)
                # 使用「最近鄰插值」放大到 640x480，保留原始像素的馬賽克顆粒感
                latest_thermal_display = cv2.resize(heatmap, (640, 480), interpolation=cv2.INTER_NEAREST)

            ser.reset_input_buffer()
    except Exception as e:
        print(f"IR Error: {e}")

# ================= 滑鼠點擊回調函數 =================
ir_pts = []
rgb_pts = []

def get_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        if latest_ir_max_temp > 40.0:
            ir_pts.append([latest_ir_max_loc[0], latest_ir_max_loc[1]])
            rgb_pts.append([x, y])
            print(f"✅ 成功記錄點 {len(ir_pts)}: RGB({x}, {y}) <--> IR({latest_ir_max_loc[0]}, {latest_ir_max_loc[1]}) Temp: {latest_ir_max_temp:.1f}C")
        else:
            print("⚠️ 溫度太低，請確保畫面中有高於 40 度的熱源再點擊。")

# ================= 主程式 =================
def main():
    global running, latest_thermal_display
    t_thread = threading.Thread(target=thermal_worker)
    t_thread.start()

    # 強制使用 1920x1080 (16:9) 真實解析度
    cap = cv2.VideoCapture('/dev/video-camera0', cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    cv2.namedWindow('RGB View', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('RGB View', 1280, 720) 
    cv2.setMouseCallback('RGB View', get_click)
    
    cv2.namedWindow('Thermal View (80x62)', cv2.WINDOW_NORMAL)

    print("\n================ 完美裁切範圍標定開始 ================")
    print("請看著「Thermal View」視窗，將熱源依序推到熱像儀畫面的最邊緣。")
    print("然後在「RGB View」畫面上，點擊該熱源的中心點！(共需 4 個點)")
    print("===================================================\n")

    while len(ir_pts) < 4:
        ret, frame = cap.read()
        if not ret:
            break
        
        cv2.putText(frame, f"Collected: {len(ir_pts)}/4", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 4)
        cv2.putText(frame, f"IR Max Temp: {latest_ir_max_temp:.1f}C", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
        
        for pt in rgb_pts:
            cv2.circle(frame, (pt[0], pt[1]), 8, (255, 0, 0), -1)

        cv2.imshow('RGB View', frame)
        
        # 顯示即時熱力圖
        if latest_thermal_display is not None:
            cv2.imshow('Thermal View (80x62)', latest_thermal_display)

        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

    if len(ir_pts) == 4:
        print("\n🎉 你所點擊的四個 RGB 極限邊界點座標為:")
        for i, pt in enumerate(rgb_pts):
            print(f"點 {i+1}: X={pt[0]}, Y={pt[1]}")
        print("\n請利用這四個點，計算出最安全的 ROI_X_MIN, ROI_X_MAX, ROI_Y_MIN, ROI_Y_MAX！")

    running = False
    t_thread.join()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()