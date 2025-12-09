import tkinter as tk
from tkinter import filedialog, ttk, messagebox
import cv2
from PIL import Image, ImageTk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import sys
import time

class ImageProcessorApp:
    def __init__(self, master):
        self.master = master
        master.title("Aplikasi Pengolahan Citra Digital")
        master.geometry("1450x900")
        
        # Mengatur batas rekursi (penting untuk operasi berat tertentu di GUI)
        sys.setrecursionlimit(5000)

        # 1. Inisialisasi Variabel Global
        self.original_image = None   # Menyimpan gambar asli yang dimuat
        self.processed_image = None  # Menyimpan hasil pengolahan
        self.current_frame = None    # Menyimpan frame saat ini (untuk kamera)
        
        # Status Kamera
        self.is_camera_running = False
        self.cap = None
        self.camera_delay = 10      
        self.after_id = None 
        
        # Status Geometri (Rotasi & Flip)
        self.rotation_deg = 0
        self.is_flipped_h = False
        self.is_flipped_v = False
        
        # Variabel untuk Tombol Toggle (Checkbutton)
        self.flip_h_var = tk.BooleanVar(value=False)
        self.flip_v_var = tk.BooleanVar(value=False)
        
        # Pengaturan Kompresi
        self.default_compress_quality = 90
        
        # Status Fitur yang Dipilih
        self.selected_feature = tk.StringVar(value='none')
        self.edge_method = tk.StringVar(value='sobel') 
        self.edge_frame = None

        # Pengaturan Throttling (Agar aplikasi tidak lag saat geser slider)
        self.last_process_time = 0
        self.process_interval = 0.15 
        self.cached_result = None

        # 2. Setup Plotting (Matplotlib)
        # Membuat dua area grafik untuk Histogram (Asli & Hasil)
        self.fig_orig, self.ax_orig = plt.subplots(figsize=(4,3))
        self.fig_proc, self.ax_proc = plt.subplots(figsize=(4,3))
        # Mengatur margin agar grafik rapi
        self.fig_orig.subplots_adjust(left=0.15, right=0.95, top=0.9, bottom=0.2)
        self.fig_proc.subplots_adjust(left=0.15, right=0.95, top=0.9, bottom=0.2)

        #  3. Layout GUI Utama 
        self.main_frame = ttk.Frame(master, padding=12)
        self.main_frame.pack(fill=tk.BOTH, expand=True)

        # Panel Kiri: Berisi tombol-tombol kontrol
        self.control_frame = ttk.LabelFrame(self.main_frame, text="⚙️ Kontrol & Fitur", padding=10)
        self.control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=8)

        # Panel Kanan: Berisi tampilan gambar
        self.display_frame = ttk.Frame(self.main_frame)
        self.display_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=8, pady=8)

        # 4. Area Tampilan Gambar
        # Frame Gambar Asli (Kiri)
        self.orig_img_frame = ttk.LabelFrame(self.display_frame, text='🖼️ Gambar Asli / Live', padding=6)
        self.orig_img_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, pady=4)
        self.orig_label = ttk.Label(self.orig_img_frame)
        self.orig_label.pack(pady=6)
        # Menempelkan grafik Matplotlib ke Tkinter
        self.canvas_orig = FigureCanvasTkAgg(self.fig_orig, master=self.orig_img_frame)
        self.canvas_orig.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Frame Gambar Hasil (Kanan)
        self.proc_img_frame = ttk.LabelFrame(self.display_frame, text='✨ Gambar Hasil', padding=6)
        self.proc_img_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=4, pady=4)
        self.proc_label = ttk.Label(self.proc_img_frame)
        self.proc_label.pack(pady=6)
        self.canvas_proc = FigureCanvasTkAgg(self.fig_proc, master=self.proc_img_frame)
        self.canvas_proc.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # 5. Membangun Komponen Kontrol
        self.setup_file_camera_controls()     # Tombol Load/Kamera
        ttk.Separator(self.control_frame, orient='horizontal').pack(fill='x', pady=6)
        
        self.setup_geometry_controls()        # Tombol Rotate/Flip
        ttk.Separator(self.control_frame, orient='horizontal').pack(fill='x', pady=6)

        self.setup_action_buttons()           # Tombol Resize/Compress/Save
        ttk.Separator(self.control_frame, orient='horizontal').pack(fill='x', pady=6)

        self.setup_feature_selection()        # Radio Button Pilihan Filter
        
        # Frame khusus untuk Slider (muncul dinamis)
        self.slider_frame = ttk.Frame(self.control_frame)
        self.slider_frame.pack(fill=tk.X, pady=6)
        self.setup_sliders()
        self.setup_edge_selector()

        # Tampilkan Placeholder awal (Kotak abu-abu)
        self.setup_placeholder(self.orig_label, 'Muat Gambar / Kamera', self.ax_orig, self.canvas_orig)
        self.setup_placeholder(self.proc_label, 'Hasil Proses', self.ax_proc, self.canvas_proc)

        # Event Listener: Jika fitur berubah, update slider
        self.selected_feature.trace_add('write', self.update_slider_visibility)
        # Event Listener: Jika aplikasi ditutup
        self.master.protocol("WM_DELETE_WINDOW", self.on_closing)

    # BAGIAN 1: UI

    def setup_file_camera_controls(self):
        """Membuat tombol Muat Gambar dan Kontrol Kamera."""
        self.browse_btn = ttk.Button(self.control_frame, text='📂 Muat Gambar', command=self.load_image)
        self.browse_btn.pack(fill=tk.X, pady=4)

        cam_frame = ttk.Frame(self.control_frame)
        cam_frame.pack(fill=tk.X, pady=4)
        self.start_camera_btn = ttk.Button(cam_frame, text='📹 Start Camera', command=self.start_live_camera)
        self.start_camera_btn.pack(side=tk.LEFT, expand=True, fill=tk.X)
        self.stop_camera_btn = ttk.Button(cam_frame, text='⏹️ Stop Camera', command=self.stop_live_camera, state=tk.DISABLED)
        self.stop_camera_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4,0))

        self.capture_btn = ttk.Button(self.control_frame, text='📸 Ambil Foto', command=self.capture_photo, state=tk.DISABLED)
        self.capture_btn.pack(fill=tk.X, pady=4)

    def setup_geometry_controls(self):
        """Membuat tombol Rotasi dan Flip."""
        ttk.Label(self.control_frame, text='Geometri (Panel Kanan):').pack(anchor='w', pady=(0, 4))
        
        self.rotate_btn = ttk.Button(self.control_frame, text='🔄 Rotate 90°', command=self.rotate_image)
        self.rotate_btn.pack(fill=tk.X, pady=2)
        
        flip_frame = ttk.Frame(self.control_frame)
        flip_frame.pack(fill=tk.X)
        
        self.flip_h_btn = ttk.Checkbutton(flip_frame, text='↔️ Flip H', 
                                          command=lambda: self.apply_simple_transform('flip_h'),
                                          variable=self.flip_h_var, 
                                          style='Toolbutton') 
        self.flip_h_btn.pack(side=tk.LEFT, expand=True, fill=tk.X)
        
        self.flip_v_btn = ttk.Checkbutton(flip_frame, text='↕️ Flip V', 
                                          command=lambda: self.apply_simple_transform('flip_v'),
                                          variable=self.flip_v_var, 
                                          style='Toolbutton')
        self.flip_v_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4,0))

    def setup_action_buttons(self):
        """Membuat tombol Resize, Kompresi, dan Simpan."""
        # Tombol Resize (Langsung Simpan)
        self.resize_btn = ttk.Button(self.control_frame, text='Resize (0.5x)', command=self.resize_image_static_and_save, state=tk.DISABLED)
        self.resize_btn.pack(fill=tk.X, pady=4)

        # Tombol Kompresi (Langsung Simpan)
        self.compress_btn = ttk.Button(self.control_frame, text='Kompresi Gambar', command=self.compress_image_on_click, state=tk.DISABLED)
        self.compress_btn.pack(fill=tk.X, pady=4)
        
        self.save_btn = ttk.Button(self.control_frame, text='💾 Simpan Hasil', command=self.save_processed_image, state=tk.DISABLED)
        self.save_btn.pack(fill=tk.X, pady=6)
        
    def setup_feature_selection(self):
        """Membuat daftar Radio Button untuk memilih 10 Fitur."""
        frame = ttk.Frame(self.control_frame)
        frame.pack(fill=tk.X, pady=4)
        ttk.Label(frame, text='Pilih Filter:').pack(anchor='w')

        features = [
            ("1. Grayscale", 'grayscale'),
            ("2. Citra Negatif", 'citra_negatif'),
            ("3. Kecerahan", 'brightness'),
            ("4. Kontras", 'kontras_perkalian'),
            ("5. Thresholding", 'thresholding'),
            ("6. Histogram Equalization", 'hist_equalization'),
            ("7. Blur", 'blur_rerata'),
            ("8. Sharpening ", 'sharpening'),
            ("9. Deteksi Tepi", 'deteksi_tepi'),
            ("10. Noise Filter ", 'noise_median'),
        ]

        for txt, val in features:
            rb = ttk.Radiobutton(frame, text=txt, variable=self.selected_feature, value=val, command=self.process_image_on_click)
            rb.pack(anchor='w', pady=2)
            # Logika agar bisa di-uncheck
            rb.bind('<Button-1>', lambda event, v=val: self.on_radio_click(event, v))

    def on_radio_click(self, event, value):
        """Menangani klik pada radio button (untuk fitur uncheck)."""
        if self.selected_feature.get() == value:
            self.selected_feature.set('none') 
            self.reset_parameter_values()
            self.process_image_on_click()     
            return "break"

    def reset_parameter_values(self):
        """Mereset nilai slider ke default saat fitur diganti."""
        feature = self.selected_feature.get()
        if feature == "brightness": self.slider_scale.set(0)
        elif feature == "kontras_perkalian": self.slider_scale.set(100)
        elif feature == "thresholding": self.slider_scale.set(128)
        elif feature == "blur_rerata": self.slider_scale.set(1)
        elif feature == "noise_median": self.slider_scale.set(3)
        elif feature == "sharpening": self.slider_scale.set(10)
        self.edge_method.set("Sobel")

    def setup_sliders(self):
        """Menyiapkan komponen slider (Scale)."""
        self.slider_controls = ttk.Frame(self.slider_frame)
        self.slider_controls.pack(fill=tk.X)
        
        self.slider_label_text = tk.StringVar(value="Nilai Parameter:")
        self.slider_text_label = ttk.Label(self.slider_controls, textvariable=self.slider_label_text)
        self.slider_scale = ttk.Scale(self.slider_controls, from_=-100, to=255, orient=tk.HORIZONTAL, command=self.on_slider_change)
        self.slider_value_label = ttk.Label(self.slider_controls, text="Value: 0")
        
        self.all_interactive = [self.slider_text_label, self.slider_scale, self.slider_value_label]
        self.update_slider_visibility()
        
    def setup_edge_selector(self):
        """Menyiapkan ComboBox khusus untuk metode Deteksi Tepi."""
        self.edge_frame = ttk.Frame(self.control_frame)
        ttk.Label(self.edge_frame, text='Pilih Metode Tepi:').pack(anchor='w', pady=(4, 4))
        edge_methods = ['Sobel', 'Prewitt', 'Roberts', 'Laplace', 'Canny']
        self.edge_combobox = ttk.Combobox(self.edge_frame, textvariable=self.edge_method, values=edge_methods, state="readonly")
        self.edge_combobox.set('Sobel')
        self.edge_combobox.pack(fill=tk.X, pady=(0, 8))
        self.edge_combobox.bind("<<ComboboxSelected>>", self.process_image_on_click)

    def update_slider_visibility(self, *args):
        """Mengatur slider mana yang muncul berdasarkan fitur yang dipilih."""
        feature = self.selected_feature.get()
        
        # Konfigurasi parameter slider untuk setiap fitur: (Label, Min, Max, Default)
        configs = {
            "brightness": ("Kecerahan Delta:", -100, 100, 0),
            "kontras_perkalian": ("Faktor Kontras (x100):", 50, 300, 100),
            "thresholding": ("Nilai Threshold (0-255):", 0, 255, 128),
            "blur_rerata": ("Ukuran Kernel (Ganjil):", 1, 21, 1),
            "noise_median": ("Kernel Median (Ganjil):", 1, 15, 3),
            "sharpening": ("Kekuatan Tajam (0-50):", 0, 50, 10),
        }

        # Sembunyikan semua dulu
        for w in self.all_interactive: w.pack_forget()
        if self.edge_frame: self.edge_frame.pack_forget()

        # Tampilkan jika fitur butuh slider
        if feature in configs:
            lbl, min_v, max_v, def_v = configs[feature]
            self.slider_label_text.set(lbl)
            self.slider_scale.config(from_=min_v, to=max_v)
            
            current_val = self.slider_scale.get()
            if current_val < min_v or current_val > max_v or (feature not in self.slider_label_text.get()):
                 self.slider_scale.set(def_v)

            self.update_label_val(feature, self.slider_scale.get())
            self.slider_text_label.pack(anchor='w')
            self.slider_scale.pack(fill=tk.X)
            self.slider_value_label.pack(anchor='w')
        
        # Tampilkan pilihan metode jika fitur deteksi tepi aktif
        if feature == "deteksi_tepi":
            self.edge_frame.pack(fill=tk.X, pady=6)
            
        # Jalankan pemrosesan ulang
        self.process_image_interaktif()

    def update_label_val(self, feature, val):
        """Mengupdate teks angka di sebelah slider."""
        val = float(val)
        if feature == "blur_rerata" or feature == "noise_median":
            k = int(val)
            k = k if k%2!=0 else k+1
            self.slider_value_label.config(text=f"Kernel: {k}x{k}")
        elif feature == "kontras_perkalian":
            self.slider_value_label.config(text=f"Faktor: {val/100.0:.2f}x")
        elif feature == "sharpening":
            self.slider_value_label.config(text=f"Kekuatan: {val/10.0:.1f}") 
        else:
            self.slider_value_label.config(text=f"Value: {int(val)}")

    def on_slider_change(self, val=None):
        self.update_label_val(self.selected_feature.get(), self.slider_scale.get())
        self.process_image_interaktif()

    # BAGIAN 2: LOGIKA PENGOLAHAN CITRA

    def op_konversi_grayscale(self, image_bgr):
        """Mengubah gambar warna (BGR) ke Grayscale menggunakan rumus Luminosity."""
        img_float = image_bgr.astype(np.float64)
        # Y = 0.299*R + 0.587*G + 0.114*B
        gray = 0.299*img_float[:,:,2] + 0.587*img_float[:,:,1] + 0.114*img_float[:,:,0]
        return gray.astype(np.uint8)

    def op_citra_negatif(self, image):
        """Membuat citra negatif (255 - pixel)."""
        return 255 - image 

    def op_pencerahan(self, image, delta):
        """Mengubah kecerahan dengan operasi penjumlahan/pengurangan."""
        img_temp = image.astype(np.int16) + delta
        return np.clip(img_temp, 0, 255).astype(np.uint8) 
    

    def op_kontras_perkalian(self, image, factor):
        """Mengubah kontras dengan operasi perkalian."""
        img_temp = image.astype(np.float64) * factor
        return np.clip(img_temp, 0, 255).astype(np.uint8) 

    def op_threshold(self, image_gray, t_val):
        """Membuat citra biner berdasarkan nilai ambang (Thresholding)."""
        res = np.zeros_like(image_gray)
        res[image_gray > t_val] = 255 
        return res

    def op_hist_eq(self, image_gray):
        """Meningkatkan kontras menggunakan Histogram Equalization (CDF)."""
        hist, _ = np.histogram(image_gray.flatten(), 256, [0,256])
        cdf = hist.cumsum()
        cdf_m = np.ma.masked_equal(cdf, 0)
        cdf_m = (cdf_m - cdf_m.min())*255/(cdf_m.max()-cdf_m.min())
        cdf = np.ma.filled(cdf_m, 0).astype('uint8')
        return cdf[image_gray]

    def op_rle(self, img_gray):
        """Menghitung ukuran kompresi RLE (Run Length Encoding)."""
        pixels = img_gray.flatten()
        if len(pixels) == 0: return 0,0
        encoded = []
        prev = pixels[0]
        count = 1
        for p in pixels[1:]:
            if p == prev and count < 255:
                count += 1
            else:
                encoded.append((prev, count))
                prev = p
                count = 1
        encoded.append((prev, count))
        orig_bits = len(pixels)*8
        comp_bits = len(encoded)*16 
        return orig_bits, comp_bits

    # BAGIAN 3: GEOMETRI & ACTIONS

    def apply_simple_transform(self, transform_type):
        """Mengatur status Flip Horizontal/Vertikal (Non-Permanen)."""
        if self.original_image is None and not self.is_camera_running:
            self.flip_h_var.set(False)
            self.flip_v_var.set(False)
            messagebox.showinfo('Info', 'Muat gambar atau mulai kamera terlebih dahulu.')
            return

        if transform_type == 'flip_h':
            self.is_flipped_h = self.flip_h_var.get()
        elif transform_type == 'flip_v':
            self.is_flipped_v = self.flip_v_var.get()

        self.process_image_on_click() 

    def rotate_image(self):
        """Menambah sudut rotasi 90 derajat (Non-Permanen)."""
        if self.original_image is None and not self.is_camera_running:
            messagebox.showinfo('Info', 'Muat gambar atau mulai kamera terlebih dahulu.')
            return

        self.rotation_deg = (self.rotation_deg + 90) % 360
        self.process_image_on_click()

    # BAGIAN 4: PIPELINE PEMROSESAN UTAMA

    def _apply_filter(self, img, feature):
        """Fungsi inti yang menerapkan filter yang dipilih ke gambar."""
        if img is None: return None
        
        is_bgr = len(img.shape) == 3
        
        # Daftar fitur yang wajib diubah ke grayscale
        gray_feats = ["thresholding", "deteksi_tepi", "kompresi_rle"]
        
        img_proc = img
        if feature == "grayscale":
            return self.op_konversi_grayscale(img) if is_bgr else img
        if feature in gray_feats and is_bgr:
            img_proc = self.op_konversi_grayscale(img)
            
        # Penerapan Fitur
        if feature == "citra_negatif":
            return self.op_citra_negatif(img_proc)
            
        elif feature == "brightness":
            return self.op_pencerahan(img_proc, int(self.slider_scale.get()))
            
        elif feature == "kontras_perkalian":
            return self.op_kontras_perkalian(img_proc, self.slider_scale.get()/100.0)
            
        elif feature == "thresholding":
            return self.op_threshold(img_proc, int(self.slider_scale.get()))
        
        elif feature == "hist_equalization":
            if is_bgr:
                # Konversi ke YUV, equalisasi channel Y, kembalikan ke BGR
                yuv = cv2.cvtColor(img_proc, cv2.COLOR_BGR2YUV)
                yuv[:,:,0] = self.op_hist_eq(yuv[:,:,0])
                return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
            else:
                return self.op_hist_eq(img_proc)
        
        elif feature == "blur_rerata":
            k = int(self.slider_scale.get())
            k = k if k%2!=0 else k+1
            if k <= 1: return img_proc
            return cv2.blur(img, (k,k)) 
            
        elif feature == "sharpening":
            # Menggunakan Unsharp Masking (Original + Amount * HighFreq)
            val = self.slider_scale.get() / 10.0 
            if val <= 0: return img_proc
            blurred = cv2.GaussianBlur(img_proc, (0, 0), 3)
            return cv2.addWeighted(img_proc, 1.0 + val, blurred, -val, 0)
            
        elif feature == "noise_median": 
            k = int(self.slider_scale.get())
            k = k if k%2!=0 else k+1
            if k <= 1: return img_proc
            return cv2.medianBlur(img, k)
            
        elif feature == "deteksi_tepi":
            m = self.edge_method.get().lower()
            if m == 'sobel':
                gx = cv2.Sobel(img_proc, cv2.CV_64F, 1, 0, ksize=3)
                gy = cv2.Sobel(img_proc, cv2.CV_64F, 0, 1, ksize=3)
                return cv2.convertScaleAbs(cv2.magnitude(gx, gy))
            if m == 'prewitt':
                kx = np.array([[1,1,1],[0,0,0],[-1,-1,-1]])
                ky = np.array([[-1,0,1],[-1,0,1],[-1,0,1]])
                gx = cv2.filter2D(img_proc, cv2.CV_64F, kx)
                gy = cv2.filter2D(img_proc, cv2.CV_64F, ky)
                return cv2.convertScaleAbs(cv2.magnitude(gx, gy))
            if m == 'roberts':
                kx = np.array([[1, 0], [0, -1]])
                ky = np.array([[0, 1], [-1, 0]])
                gx = cv2.filter2D(img_proc, cv2.CV_64F, kx)
                gy = cv2.filter2D(img_proc, cv2.CV_64F, ky)
                return cv2.convertScaleAbs(cv2.magnitude(gx, gy))
            if m == 'laplace':
                return cv2.convertScaleAbs(cv2.Laplacian(img_proc, cv2.CV_64F))
            if m == 'canny':
                return cv2.Canny(img_proc, 100, 200)
            
        return img_proc

    def process_image_interaktif(self):
        """Wrapper untuk pemrosesan gambar saat interaksi UI."""
        self.process_image_on_click()

    def process_image_on_click(self, force_process=False):
        """Mengelola logika utama: Ambil gambar -> Transformasi Geometri -> Filter -> Tampilkan."""
        feature = self.selected_feature.get()
        
        # 1. Ambil sumber gambar
        if self.is_camera_running:
            if self.current_frame is None: return
            img_raw = self.current_frame.copy()
        elif self.original_image is not None:
            img_raw = self.original_image.copy()
        else:
            # Matikan tombol jika tidak ada gambar
            self.save_btn.config(state=tk.DISABLED)
            self.compress_btn.config(state=tk.DISABLED)
            self.resize_btn.config(state=tk.DISABLED)
            return

        self.compress_btn.config(state=tk.NORMAL if not self.is_camera_running else tk.DISABLED)
        self.resize_btn.config(state=tk.NORMAL if not self.is_camera_running else tk.DISABLED)

        img_to_process = img_raw.copy()

        # 2. Terapkan Geometri (Rotasi & Flip)
        if self.rotation_deg == 90: img_to_process = cv2.rotate(img_to_process, cv2.ROTATE_90_CLOCKWISE)
        elif self.rotation_deg == 180: img_to_process = cv2.rotate(img_to_process, cv2.ROTATE_180)
        elif self.rotation_deg == 270: img_to_process = cv2.rotate(img_to_process, cv2.ROTATE_90_COUNTERCLOCKWISE)
        
        if self.is_flipped_h: img_to_process = cv2.flip(img_to_process, 1)
        if self.is_flipped_v: img_to_process = cv2.flip(img_to_process, 0)

        # 3. Jika tidak ada filter, tampilkan saja hasil geometri
        if feature == "none":
            self.processed_image = img_to_process
            self.display_image(self.processed_image, self.proc_label)
            if not self.is_camera_running:
                self.plot_histogram(self.processed_image, self.ax_proc, self.canvas_proc)
            return

        # 4. Throttling (Mencegah lag pada fitur berat saat kamera aktif)
        heavy_features = ["blur_rerata", "sharpening", "deteksi_tepi", "noise_median"]
        current_time = time.time()
        
        if self.is_camera_running and (feature in heavy_features) and not force_process:
            # Jika jeda waktu terlalu singkat, gunakan hasil cache
            if (current_time - self.last_process_time) < self.process_interval:
                if self.cached_result is not None:
                    self.processed_image = self.cached_result
                    self.display_image(self.processed_image, self.proc_label)
                return
            
            # Optimasi: Kecilkan gambar dulu sebelum diproses berat
            h, w = img_to_process.shape[:2]
            small = cv2.resize(img_to_process, (w//2, h//2))
            res_small = self._apply_filter(small, feature)
            self.processed_image = cv2.resize(res_small, (w, h), interpolation=cv2.INTER_NEAREST)
            
            self.cached_result = self.processed_image
            self.last_process_time = current_time
        else:
            # Proses normal
            self.processed_image = self._apply_filter(img_to_process, feature)

        # 5. Tampilkan Hasil
        if self.processed_image is not None:
            self.display_image(self.processed_image, self.proc_label)
            try:
                 self.plot_histogram(self.processed_image, self.ax_proc, self.canvas_proc)
            except: pass
            self.save_btn.config(state=tk.NORMAL)

    # BAGIAN 5: KAMERA, FILE, & UTILITAS

    def update_camera_feed(self):
        """Looping untuk memperbarui frame kamera."""
        if self.is_camera_running:
            ret, frame = self.cap.read()
            if ret:
                self.current_frame = frame.copy()
                
                # Tampilkan gambar MURNI di panel kiri
                self.display_image(self.current_frame, self.orig_label)
                try: self.plot_histogram(self.current_frame, self.ax_orig, self.canvas_orig)
                except: pass

                # Proses gambar di panel kanan
                self.process_image_interaktif()
                self.after_id = self.master.after(self.camera_delay, self.update_camera_feed)
            else:
                self.stop_live_camera()

    def load_image(self):
        """Membuka dialog file untuk memuat gambar."""
        self.stop_live_camera()
        path = filedialog.askopenfilename(filetypes=[('Images','*.jpg *.jpeg *.png *.bmp')])
        if path:
            self.original_image = cv2.imread(path)
            self.current_frame = self.original_image.copy()
            self.selected_feature.set('none')
            self.reset_parameter_values()
            
            # Reset Geometri
            self.rotation_deg = 0
            self.is_flipped_h = False
            self.is_flipped_v = False
            self.flip_h_var.set(False)
            self.flip_v_var.set(False)
            
            self.display_image(self.original_image, self.orig_label)
            self.plot_histogram(self.original_image, self.ax_orig, self.canvas_orig)
            self.process_image_on_click()

    def start_live_camera(self):
        """Memulai feed kamera."""
        try: self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        except: self.cap = cv2.VideoCapture(0)
        if self.cap.isOpened():
            self.is_camera_running = True
            self.start_camera_btn.config(state=tk.DISABLED)
            self.stop_camera_btn.config(state=tk.NORMAL)
            self.capture_btn.config(state=tk.NORMAL)
            self.browse_btn.config(state=tk.DISABLED)
            self.selected_feature.set('none')
            
            self.rotation_deg = 0
            self.is_flipped_h = False
            self.is_flipped_v = False
            self.flip_h_var.set(False)
            self.flip_v_var.set(False)
            
            self.update_camera_feed()
        else:
             messagebox.showerror('Error','Gagal akses kamera.')

    def stop_live_camera(self):
        """Menghentikan kamera."""
        if self.is_camera_running:
            if self.after_id: self.master.after_cancel(self.after_id)
            self.is_camera_running = False
            if self.cap: self.cap.release()
            self.start_camera_btn.config(state=tk.NORMAL)
            self.stop_camera_btn.config(state=tk.DISABLED)
            self.capture_btn.config(state=tk.DISABLED)
            self.browse_btn.config(state=tk.NORMAL)
            self.setup_placeholder(self.orig_label, 'Muat Gambar', self.ax_orig, self.canvas_orig)
            self.setup_placeholder(self.proc_label, 'Hasil', self.ax_proc, self.canvas_proc)
            self.original_image = None
            self.current_frame = None

    def capture_photo(self):
        """Mengambil snapshot dari kamera dan menghentikan feed."""
        if self.is_camera_running:
            img = self.current_frame.copy()
            # Terapkan geometri saat ini ke gambar yang diambil
            if self.rotation_deg == 90: img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            elif self.rotation_deg == 180: img = cv2.rotate(img, cv2.ROTATE_180)
            elif self.rotation_deg == 270: img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            if self.is_flipped_h: img = cv2.flip(img, 1)
            if self.is_flipped_v: img = cv2.flip(img, 0)
            
            self.stop_live_camera()
            self.original_image = img
            self.current_frame = img.copy()
            
            # Reset UI Geometri
            self.rotation_deg = 0 
            self.is_flipped_h = False
            self.is_flipped_v = False
            self.flip_h_var.set(False)
            self.flip_v_var.set(False)
            
            self.display_image(self.original_image, self.orig_label)
            self.plot_histogram(self.original_image, self.ax_orig, self.canvas_orig)
            self.process_image_on_click()

    def compress_image_on_click(self):
        """Fitur Kompresi dan langsung simpan gambar asli tanpa filter."""
        if self.original_image is None or self.is_camera_running:
            return

        img_to_save = self.original_image.copy()

        # Terapkan geometri (rotasi & flip), TANPA FILTER
        if self.rotation_deg == 90: img_to_save = cv2.rotate(img_to_save, cv2.ROTATE_90_CLOCKWISE)
        elif self.rotation_deg == 180: img_to_save = cv2.rotate(img_to_save, cv2.ROTATE_180)
        elif self.rotation_deg == 270: img_to_save = cv2.rotate(img_to_save, cv2.ROTATE_90_COUNTERCLOCKWISE)
        
        if self.is_flipped_h: img_to_save = cv2.flip(img_to_save, 1)
        if self.is_flipped_v: img_to_save = cv2.flip(img_to_save, 0)

        # Hitung ukuran sebelum dan sesudah kompresi
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 50]  # kompresi 50%
        result, encimg = cv2.imencode('.jpg', img_to_save, encode_param)

        if result:
            original_size = img_to_save.size * 8
            compressed_size = len(encimg) * 8
            ratio = (compressed_size / original_size) * 100

            info = f"Original: {original_size} bits\nCompressed: {compressed_size} bits\nRasio Kompresi: {ratio:.2f}%"
            messagebox.showinfo("Info Kompresi JPEG", info)

            # Simpan file hasil kompresi
            save_path = filedialog.asksaveasfilename(
                defaultextension='.jpg',
                filetypes=[('JPEG','*.jpg')]
            )
            if save_path:
                with open(save_path, 'wb') as f:
                    f.write(encimg)

                messagebox.showinfo("Sukses", f"Gambar asli berhasil dikompresi & disimpan:\n{save_path}")

        # Tampilkan preview tetap seperti sebelumnya
        self.processed_image = img_to_save
        self.display_image(self.processed_image, self.proc_label)
        self.plot_histogram(self.processed_image, self.ax_proc, self.canvas_proc)

    def resize_image_static_and_save(self):
        """Fitur Resize 0.5x dan langsung simpan."""
        if self.original_image is None or self.is_camera_running:
            messagebox.showinfo('Info', 'Muat gambar atau ambil foto terlebih dahulu.')
            return
        
        factor = 0.5 
        img_to_process = self.original_image.copy()
        
        # Terapkan geometri
        if self.rotation_deg == 90: img_to_process = cv2.rotate(img_to_process, cv2.ROTATE_90_CLOCKWISE)
        elif self.rotation_deg == 180: img_to_process = cv2.rotate(img_to_process, cv2.ROTATE_180)
        elif self.rotation_deg == 270: img_to_process = cv2.rotate(img_to_process, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if self.is_flipped_h: img_to_process = cv2.flip(img_to_process, 1)
        if self.is_flipped_v: img_to_process = cv2.flip(img_to_process, 0)
        
        h, w = img_to_process.shape[:2]
        new_w = int(w * factor)
        new_h = int(h * factor)

        try:
            resized_img = cv2.resize(img_to_process, (new_w, new_h), interpolation=cv2.INTER_AREA)
            messagebox.showinfo("Resize Sukses", f"Gambar diubah ukurannya menjadi {new_w}x{new_h} dan siap disimpan.")
            
            # Tampilkan dan Simpan
            self.processed_image = resized_img
            self.display_image(self.processed_image, self.proc_label)
            self.plot_histogram(self.processed_image, self.ax_proc, self.canvas_proc)
            self.save_processed_image()
            
        except Exception as e:
            messagebox.showerror("Error Resize", f"Gagal mengubah ukuran gambar: {e}")

    def save_processed_image(self):
        """Membuka dialog simpan file."""
        if self.processed_image is None: 
            messagebox.showwarning('Perhatian', 'Tidak ada gambar hasil untuk disimpan.')
            return
            
        f = filedialog.asksaveasfilename(defaultextension='.jpg', filetypes=[('JPEG','*.jpg'),('PNG','*.png')])
        if f:
            try: 
                ext = f.lower().split('.')[-1]
                if ext == 'jpg' or ext == 'jpeg':
                    cv2.imwrite(f, self.processed_image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                else: 
                    cv2.imwrite(f, self.processed_image)
                messagebox.showinfo('Sukses', f"Gambar hasil berhasil disimpan: {f}")
            except Exception as e: 
                messagebox.showerror('Error', str(e))

    def display_image(self, cv_img, label_widget, max_w=450, max_h=350):
        """Menampilkan gambar OpenCV ke label Tkinter."""
        if cv_img is None: return
        # Convert BGR (OpenCV) ke RGB (Pillow)
        if len(cv_img.shape)==3: img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        else: img = cv2.cvtColor(cv_img, cv2.COLOR_GRAY2RGB)
        pil = Image.fromarray(img)
        pil.thumbnail((max_w, max_h))
        tk_img = ImageTk.PhotoImage(pil)
        label_widget.config(image=tk_img)
        label_widget.image = tk_img

    def plot_histogram(self, cv_img, ax, canvas):
        """Menggambar histogram warna/grayscale."""
        ax.clear()
        if cv_img is None: canvas.draw(); return
        if len(cv_img.shape)==3:
            for i,c in enumerate(['b','g','r']):
                hist = cv2.calcHist([cv_img],[i],None,[256],[0,256])
                ax.plot(hist, color=c, alpha=0.7)
            ax.set_title('Histogram Warna')
        else:
            hist = cv2.calcHist([cv_img],[0],None,[256],[0,256])
            ax.plot(hist, color='k')
            ax.set_title('Histogram Grayscale')
        ax.set_xlim([0,256])
        ax.set_yticks([])
        canvas.draw()

    def setup_placeholder(self, label_widget, text, ax, canvas, max_w=450, max_h=350):
        """Menampilkan placeholder abu-abu saat tidak ada gambar."""
        img = np.full((max_h, max_w, 3), 240, dtype=np.uint8)
        cv2.putText(img, text, (int(max_w*0.1), int(max_h*0.5)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100,100,100), 2)
        pil = Image.fromarray(img)
        tk_img = ImageTk.PhotoImage(pil)
        label_widget.config(image=tk_img)
        label_widget.image = tk_img
        ax.clear()
        canvas.draw()

    def on_closing(self):
        """Membersihkan resource saat aplikasi ditutup."""
        self.stop_live_camera()
        self.master.destroy()

if __name__ == '__main__':
    root = tk.Tk()
    app = ImageProcessorApp(root)
    root.mainloop()