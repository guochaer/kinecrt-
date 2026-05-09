import os, sys, time, json, socket, numpy as np, cv2, logging, traceback

def setup_logging():
    log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tracking.log')
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [ %(levelname)s ] %(message)s',
        handlers=[logging.FileHandler(log_path, mode='w', encoding='utf-8'), logging.StreamHandler(sys.stdout)]
    )

setup_logging()
base_dir = os.path.dirname(os.path.abspath(__file__))
if sys.platform == 'win32': os.add_dll_directory(base_dir)

try:
    from pyk4a import PyK4A, Config, ColorResolution, DepthMode
    import pyk4a
except ImportError:
    logging.error("无法导入 pyk4a，请检查 SDK 是否安装及 DLL 路径")
    sys.exit(1)

class ConfigManager:
    def __init__(self, path):
        self.path, self.data, self.last_mtime = path, {}, 0
        self.load()

    def load(self):
        full_path = os.path.join(base_dir, self.path)
        try:
            if not os.path.exists(full_path): return
            mtime = os.path.getmtime(full_path)
            if mtime > self.last_mtime:
                with open(full_path, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                    if content: self.data = json.loads(content)
                self.last_mtime = mtime
        except Exception as e:
            logging.error(f"配置加载异常: {e}")

class InteractionEngine:
    def __init__(self, config_data):
        self.registry = {} 
        self.last_send_time = 0
        self.update_config(config_data)

    def update_config(self, data):
        self.c = data or {}
        self.cs = self.c.get('crop_settings', {})
        self.it = self.c.get('interaction', {})
        self.net = self.c.get('network', {})

    def get_ue_coords(self, cx, cy):
        cw = float(self.cs.get('crop_width') or 500)
        ch = float(self.cs.get('crop_height') or 400)
        tw = float(self.cs.get('target_resolution_w') or 1920)
        th = float(self.cs.get('target_resolution_h') or 1080)
        off_x, off_y = cx - (cw / 2.0), cy - (ch / 2.0)
        return (off_x / cw) * tw, -(off_y / ch) * th

    def process_frame(self, blobs):
        now = time.time()
        any_moving = 0
        point_details = []
        area_base = float(self.it.get('static_area_base', 80))
        area_tol = float(self.it.get('area_tolerance', 0.2))
        move_threshold = float(self.it.get('move_threshold', 4.0))
        this_frame_registry = {}
        matched_ids = set()
        unmatched_blob_indices = []

        for idx, (cx, cy, area) in enumerate(blobs):
            found_id = None
            best_dist = 60 
            for rid, rdata in self.registry.items():
                if rid in matched_ids: continue 
                dist = np.sqrt((cx - rdata['pos'][0])**2 + (cy - rdata['pos'][1])**2)
                if dist < best_dist:
                    best_dist = dist
                    found_id = rid
            if found_id is not None:
                matched_ids.add(found_id)
                old_p = self.registry[found_id]
                dist_moved = np.sqrt((cx - old_p['pos'][0])**2 + (cy - old_p['pos'][1])**2)
                is_physically_static = dist_moved < move_threshold
                is_area_match = abs(area - area_base) < (area_base * area_tol)
                current_state = (1 if is_area_match else old_p['current_state']) if is_physically_static else 0
                if current_state == 0: any_moving = 1
                this_frame_registry[found_id] = {'pos': (cx, cy), 'current_state': current_state, 'area': area}
            else:
                unmatched_blob_indices.append(idx)

        for idx in unmatched_blob_indices:
            cx, cy, area = blobs[idx]
            new_id = 0
            while new_id in this_frame_registry: new_id += 1
            any_moving = 1
            this_frame_registry[new_id] = {'pos': (cx, cy), 'current_state': 0, 'area': area}

        if len(this_frame_registry) != len(self.registry): any_moving = 1
        self.registry = this_frame_registry
        for rid, rdata in self.registry.items():
            mx, my = self.get_ue_coords(rdata['pos'][0], rdata['pos'][1])
            point_details.append(f"{rid},{mx:.1f},{my:.1f},{rdata['current_state']}")
        
        count = len(point_details)
        detail_str = "|".join(point_details) if count > 0 else "0"
        final_msg = f"{any_moving}|{count}|{detail_str}"

        if any_moving or (now - self.last_send_time > float(self.it.get('heartbeat_sec', 1.0))):
            self.last_send_time = now
            return final_msg
        return None

# 这里还原回最原始、最直接的连接方式，不再做繁琐的预检
def try_connect():
    try:
        # 只保留最基础的判断
        if pyk4a.connected_device_count() == 0:
            return None
        config = Config(
            color_resolution=ColorResolution.OFF, 
            depth_mode=DepthMode.NFOV_UNBINNED, 
            camera_fps=pyk4a.FPS.FPS_15,
            synchronized_images_only=False
        )
        device = PyK4A(config)
        device.start()
        logging.info("✅ Kinect 启动成功")
        return device
    except Exception as e:
        # 连接失败时彻底释放对象
        logging.warning(f"⚠️ 连接尝试失败: {e}")
        return None

cfg = ConfigManager('config.json')
engine = InteractionEngine(cfg.data)
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# 像旧版一样，先在启动前尝试连接一次
k4a = try_connect()
last_reconnect_time = time.time()

logging.info("🚀 监控启动 (稳定版 + 自动修复)...")

try:
    while True:
        loop_start = time.time()
        cfg.load()
        engine.update_config(cfg.data)
        
        # --- 自动重连块：仅当 k4a 彻底消失时触发 ---
        if k4a is None:
            # 5秒尝试一次，避免高频调用阻塞
            if time.time() - last_reconnect_time > 5.0:
                k4a = try_connect()
                last_reconnect_time = time.time()
            if k4a is None:
                time.sleep(0.5)
                continue

        try:
            # 这里的 timeout 保持和旧版一致或略高
            capture = k4a.get_capture(timeout=1000)
            
            # 如果连续拿不到画面，说明硬件虽然连着但可能挂了，强制重置
            if capture is None or capture.ir is None:
                # 给个缓冲，不要一次拿不到就断开
                continue

            ir_full = capture.ir
            h_max, w_max = ir_full.shape
            cs = engine.cs
            ys = max(0, min(int(cs.get('y_start') or 0), h_max - 10))
            xs = max(0, min(int(cs.get('x_start') or 0), w_max - 10))
            ch = max(10, min(int(cs.get('crop_height') or 400), h_max - ys))
            cw = max(10, min(int(cs.get('crop_width') or 500), w_max - xs))

            _, mask_full = cv2.threshold(ir_full, 50000, 65535, cv2.THRESH_BINARY)
            mask_u8_full = (mask_full / 256).astype(np.uint8)
            mask_roi = mask_u8_full[ys:ys+ch, xs:xs+cw]
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_roi)
            
            blobs = []
            for i in range(1, num_labels):
                area = stats[i, cv2.CC_STAT_AREA]
                if area > 10: blobs.append((centroids[i][0], centroids[i][1], area))

            packet = engine.process_frame(blobs)
            if packet:
                target = (engine.net.get('target_ip') or '127.0.0.1', int(engine.net.get('target_port') or 5001))
                sock.sendto(packet.encode(), target)

            if engine.net.get('show_window'):
                debug_view = cv2.cvtColor(mask_u8_full * 255, cv2.COLOR_GRAY2BGR)
                cv2.rectangle(debug_view, (xs, ys), (xs + cw, ys + ch), (0, 255, 0), 2)
                for rid, rdata in engine.registry.items():
                    rx, ry = rdata['pos']
                    fx, fy = int(xs + rx), int(ys + ry)
                    state = rdata.get('current_state', 0)
                    color = (255, 0, 0) if state == 1 else (0, 0, 255)
                    cv2.circle(debug_view, (fx, fy), 5, color, -1)
                    cv2.putText(debug_view, f"ID:{rid} S:{state}", (fx+10, fy), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                cv2.imshow("Kinect_Full_View", debug_view)
                if cv2.waitKey(1) & 0xFF == ord('q'): break

        except Exception as e:
            # 这里是处理核心：只要报错，就认为硬件失联，必须 stop 并设为 None
            logging.error(f"❌ 运行异常: {e}")
            if k4a:
                try: k4a.stop()
                except: pass
            k4a = None 
            last_reconnect_time = time.time()
            time.sleep(1)

        # 动态帧率控制
        fps_val = float((cfg.data.get('scanning') or {}).get('active_scan_fps', 15))
        wait = (1.0 / fps_val) - (time.time() - loop_start)
        if wait > 0: time.sleep(wait)

except KeyboardInterrupt: pass
finally:
    if k4a:
        try: k4a.stop()
        except: pass
    sock.close()
    cv2.destroyAllWindows()