import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import ImageTk, Image, ImageOps, ImageDraw
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import os
import threading

# --- 1. KONFIGURASI ---
MODEL_PATH = 'model_kucing_pro.keras'
TRAIN_DIR = 'train'
IMG_SIZE = (160, 160)       # Input Model AI
DISPLAY_SIZE = (480, 360)   # Ukuran Layar Canvas (4:3 Ratio) - Fixed!

# Variabel Global
MODEL = None
CLASS_NAMES = []
cap = None      
camera_on = False 
current_image = None # Untuk mencegah garbage collection

# Warna (Cyberpunk/Dark Theme Clean)
C_BG = "#121212"
C_CARD = "#000000" # Hitam pekat untuk layar
C_TXT = "#FFFFFF"
C_SUB = "#AAAAAA"
C_ACCENT = "#2962FF" # Biru Elektrik
C_SUCCESS = "#00C853"
C_WARN = "#FFD600"
C_ERR = "#FF1744"

# --- 2. ENGINE DISPLAY (JANTUNG APLIKASI) ---
def letterbox_image(img_pil, target_size):
    img_w, img_h = img_pil.size
    target_w, target_h = target_size
    
    # Hitung rasio
    ratio = min(target_w/img_w, target_h/img_h)
    new_w = int(img_w * ratio)
    new_h = int(img_h * ratio)
    
    # Resize gambar asli
    img_resized = img_pil.resize((new_w, new_h), Image.Resampling.LANCZOS)
    
    # Buat background hitam (Canvas kosong)
    new_img = Image.new("RGB", target_size, (0, 0, 0))
    
    # Tempel gambar di tengah-tengah background hitam
    offset_x = (target_w - new_w) // 2
    offset_y = (target_h - new_h) // 2
    new_img.paste(img_resized, (offset_x, offset_y))
    
    return new_img

def update_canvas(img_pil):
    """Update tampilan di Canvas"""
    global current_image
    
    # Proses Letterbox (Anti-Gepeng)
    final_img = letterbox_image(img_pil, DISPLAY_SIZE)
    
    # Konversi ke Tkinter
    img_tk = ImageTk.PhotoImage(final_img)
    
    # Simpan di global variable (PENTING! Biar gak hilang/kedip)
    current_image = img_tk 
    
    # Gambar di Canvas
    canvas.create_image(0, 0, anchor=tk.NW, image=img_tk)

def draw_text_on_canvas(text):
    """Menulis teks di layar hitam (saat idle)"""
    global current_image
    
    # Buat gambar hitam kosong
    img = Image.new("RGB", DISPLAY_SIZE, (20, 20, 20))
    draw = ImageDraw.Draw(img)
    
    # (Opsional) Gambar ikon sederhana atau garis silang kalau mau
    # Disini kita pakai teks saja
    img_tk = ImageTk.PhotoImage(img)
    current_image = img_tk
    
    canvas.create_image(0, 0, anchor=tk.NW, image=img_tk)
    canvas.create_text(DISPLAY_SIZE[0]//2, DISPLAY_SIZE[1]//2, text=text, fill="gray", font=("Segoe UI", 12))

# --- 3. LOGIKA AI & KAMERA ---
def load_resources(lbl_stat):
    global MODEL, CLASS_NAMES
    try:
        MODEL = tf.keras.models.load_model(MODEL_PATH)
        if os.path.exists(TRAIN_DIR):
            CLASS_NAMES = sorted(os.listdir(TRAIN_DIR))
        else:
            CLASS_NAMES = ['Abyssinian', 'Bengal', 'Persian', 'Siamese', 'Sphynx']
        
        lbl_stat.config(text="System Ready.")
        btn_upl.config(state=tk.NORMAL)
        btn_cam.config(state=tk.NORMAL)
        draw_text_on_canvas("Silakan Pilih Mode")
        
    except Exception as e:
        lbl_stat.config(text="Error Loading Model")
        messagebox.showerror("Error", str(e))

def process_prediction(img_array):
    """Proses AI umum"""
    try:
        img_pre = preprocess_input(img_array)
        preds = MODEL.predict(img_pre, verbose=0)
        idx = np.argmax(preds)
        conf = np.max(preds) * 100
        return CLASS_NAMES[idx], conf
    except:
        return "Error", 0

def stop_camera():
    global cap, camera_on
    camera_on = False
    if cap is not None:
        cap.release()
        cap = None
    
    # Reset UI
    btn_cam.config(text="▶ Mulai Kamera", bg="#333")
    draw_text_on_canvas("Kamera Nonaktif")
    
    lbl_res_main.config(text="---", fg=C_SUB)
    lbl_res_sub.config(text="Menunggu Input...")

def video_loop():
    global cap, camera_on
    if camera_on and cap.isOpened():
        ret, frame = cap.read()
        if ret:
            # 1. AI Processing
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_ai = cv2.resize(img_rgb, IMG_SIZE)
            img_ai = np.expand_dims(img_ai, axis=0)
            
            label, conf = process_prediction(img_ai)
            
            # Update Teks
            color = C_SUCCESS if conf > 70 else C_WARN
            lbl_res_main.config(text=label, fg=color)
            lbl_res_sub.config(text=f"Live Confidence: {conf:.1f}%")
            
            # 2. Display Processing
            img_pil = Image.fromarray(img_rgb)
            update_canvas(img_pil)
            
            # Loop 
            root.after(15, video_loop)
        else:
            stop_camera()

def toggle_camera():
    global cap, camera_on
    
    if camera_on:
        stop_camera()
    else:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("Error", "Kamera tidak terdeteksi")
            return
            
        cap.set(3, 640)
        cap.set(4, 480)
        camera_on = True
        
        btn_cam.config(text="⏹ Stop Kamera", bg=C_ERR)
        lbl_res_main.config(text="Loading Camera...", fg=C_SUB)
        video_loop()

def action_upload():
    if camera_on: stop_camera()
    
    filename = filedialog.askopenfilename(filetypes=[('Images', '*.jpg *.png *.jpeg')])
    if filename:
        # 1. Display
        img_pil = Image.open(filename)
        update_canvas(img_pil)
        
        # 2. Predict
        img_ai = tf.keras.utils.load_img(filename, target_size=IMG_SIZE)
        img_arr = tf.keras.utils.img_to_array(img_ai)
        img_arr = np.expand_dims(img_arr, axis=0)
        
        label, conf = process_prediction(img_arr)
        
        color = C_SUCCESS if conf > 70 else C_WARN
        lbl_res_main.config(text=label, fg=color)
        lbl_res_sub.config(text=f"Akurasi: {conf:.1f}%")

# --- 4. LAYOUT GUI (FIXED SIZE) ---
root = tk.Tk()
root.title("Deteksi Ras Kucing")
root.geometry("540x720")
root.configure(bg=C_BG)
root.resizable(False, False) # Kunci ukuran window agar layout tidak rusak

# Header
tk.Label(root, text="🐱 DETEKSI RAS KUCING", font=("Segoe UI", 18, "bold"), bg=C_BG, fg=C_TXT).pack(pady=(20, 5))

# CANVAS (Layar TV) - Ukuran Fixed
canvas_frame = tk.Frame(root, bg=C_CARD, bd=2, relief=tk.SUNKEN)
canvas_frame.pack(pady=10)

canvas = tk.Canvas(canvas_frame, width=DISPLAY_SIZE[0], height=DISPLAY_SIZE[1], bg="black", highlightthickness=0)
canvas.pack()

# Initial Text
draw_text_on_canvas("Memuat Model AI...")

# Tombol Control
btn_frame = tk.Frame(root, bg=C_BG)
btn_frame.pack(pady=15)

btn_upl = tk.Button(btn_frame, text="📂 Upload Foto", command=action_upload, 
                    font=("Segoe UI", 11), bg="#333", fg="white", width=16, height=2, bd=0, state=tk.DISABLED)
btn_upl.grid(row=0, column=0, padx=10)

btn_cam = tk.Button(btn_frame, text="▶ Mulai Kamera", command=toggle_camera, 
                    font=("Segoe UI", 11), bg="#333", fg="white", width=16, height=2, bd=0, state=tk.DISABLED)
btn_cam.grid(row=0, column=1, padx=10)

# Result Display
res_frame = tk.Frame(root, bg=C_BG)
res_frame.pack(pady=10)

lbl_res_main = tk.Label(res_frame, text="---", font=("Segoe UI", 24, "bold"), bg=C_BG, fg=C_SUB)
lbl_res_main.pack()

lbl_res_sub = tk.Label(res_frame, text="Menunggu Input...", font=("Segoe UI", 12), bg=C_BG, fg=C_SUB)
lbl_res_sub.pack()

# Footer
lbl_status = tk.Label(root, text="Initializing...", bg="#1a1a1a", fg="#666", anchor="w", padx=10)
lbl_status.pack(side="bottom", fill="x")

# Start
threading.Thread(target=load_resources, args=(lbl_status,), daemon=True).start()
root.protocol("WM_DELETE_WINDOW", lambda: (stop_camera(), root.destroy()))
root.mainloop()