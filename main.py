import sys, os, json, threading
from pathlib import Path
import numpy as np
import sounddevice as sd
import soundfile as sf
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QSlider, QComboBox, QGridLayout, QFrame,
    QScrollArea, QMessageBox, QProgressBar, QGroupBox, QCheckBox)

APP_DIR = Path(__file__).parent
LIBRARY_FILE = APP_DIR / "library.json"

def load_audio(path):
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return data, sr

class AudioEngine:
    def __init__(self):
        self.lock = threading.RLock()
        self.stream = None
        self.clips = {}
        self.active = []
        self.master = 0.8
        self.bass = 1.0
        self.sub = 1.0
        self.dist = 0.0
        self.mix = 1.0
        self.device = None
        self.sample_rate = 48000
        self.blocksize = 512
        self.running = False

    def devices(self):
        result = []
        for i, d in enumerate(sd.query_devices()):
            if d.get("max_output_channels", 0) > 0:
                result.append((i, f'{d["name"]} ({d["max_output_channels"]} ch)'))
        return result

    def start(self):
        if self.running: return
        try:
            self.stream = sd.OutputStream(device=self.device, samplerate=self.sample_rate,
                channels=2, blocksize=self.blocksize, dtype="float32", callback=self.callback)
            self.stream.start()
            self.running = True
        except Exception as e:
            raise RuntimeError(f"Не удалось открыть аудиовыход: {e}")

    def stop(self):
        if self.stream:
            try: self.stream.stop(); self.stream.close()
            except Exception: pass
        self.stream = None
        self.running = False
        with self.lock: self.active.clear()

    def play(self, key):
        if key not in self.clips: return
        data, sr = self.clips[key]
        if sr != self.sample_rate:
            # Linear interpolation resampling, adequate for soundboard playback.
            n = max(1, int(len(data) * self.sample_rate / sr))
            x_old = np.linspace(0, 1, len(data), endpoint=False)
            x_new = np.linspace(0, 1, n, endpoint=False)
            data = np.stack([np.interp(x_new, x_old, data[:, c]) for c in range(data.shape[1])], axis=1).astype("float32")
        if data.shape[1] == 1: data = np.repeat(data, 2, axis=1)
        elif data.shape[1] > 2: data = data[:, :2]
        with self.lock:
            self.active.append({"data": data, "pos": 0})

    def callback(self, outdata, frames, time_info, status):
        out = np.zeros((frames, 2), dtype=np.float32)
        with self.lock:
            keep = []
            for item in self.active:
                data, pos = item["data"], item["pos"]
                take = min(frames, len(data) - pos)
                if take > 0:
                    out[:take] += data[pos:pos+take]
                    pos += take
                if pos < len(data):
                    item["pos"] = pos
                    keep.append(item)
            self.active = keep
        # Simple real-time low-frequency enhancement + saturation.
        # Bass controls are intentionally gain-limited to reduce speaker damage.
        bass_gain = max(0.0, min(self.bass, 4.0))
        sub_gain = max(0.0, min(self.sub, 4.0))
        if bass_gain != 1.0 or sub_gain != 1.0:
            # One-pole low-pass split: low band gets bass gain, very-low band gets sub gain.
            a = 1.0 - np.exp(-2*np.pi*150/self.sample_rate)
            b = 1.0 - np.exp(-2*np.pi*55/self.sample_rate)
            low = np.zeros_like(out); sub = np.zeros_like(out)
            # Stateless block filter approximation; smooth within each block.
            for i in range(frames):
                if i == 0:
                    low[i] = out[i] * a
                    sub[i] = out[i] * b
                else:
                    low[i] = low[i-1] + a * (out[i] - low[i-1])
                    sub[i] = sub[i-1] + b * (out[i] - sub[i-1])
            out = out + (bass_gain-1.0)*low + (sub_gain-1.0)*sub
        if self.dist > 0:
            drive = 1.0 + self.dist * 18.0
            shaped = np.tanh(out * drive) / np.tanh(drive)
            out = out * (1-self.dist) + shaped * self.dist
        out *= self.master
        # Soft limiter keeps output from exceeding full scale.
        out = np.tanh(out * 1.15) / np.tanh(1.15)
        outdata[:] = out

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SOUNDPAD PRO MAX")
        self.resize(1120, 760)
        self.engine = AudioEngine()
        self.library = []
        self.buttons = {}
        self._build_ui()
        self._load_library()
        self.refresh_devices()
        self.setStyleSheet("""
        QMainWindow, QWidget { background:#10131c; color:#e8eaf2; font-family:Segoe UI; font-size:10pt; }
        QFrame#Panel, QGroupBox { background:#191e2b; border:1px solid #2a3246; border-radius:12px; }
        QGroupBox { margin-top:12px; padding:12px; font-weight:700; }
        QGroupBox::title { subcontrol-origin:margin; left:12px; padding:0 6px; color:#a78bfa; }
        QPushButton { background:#252c3e; border:1px solid #39445f; border-radius:9px; padding:9px 12px; }
        QPushButton:hover { background:#343d56; border-color:#8b5cf6; }
        QPushButton#Primary { background:#7048d8; border:0; font-weight:700; }
        QPushButton#Primary:hover { background:#8059ec; }
        QPushButton#Clip { background:#20283a; min-height:68px; text-align:left; font-weight:600; }
        QPushButton#Clip:hover { background:#34304f; border:1px solid #a78bfa; }
        QSlider::groove:horizontal { height:6px; background:#343d52; border-radius:3px; }
        QSlider::handle:horizontal { background:#a78bfa; width:15px; margin:-5px 0; border-radius:7px; }
        QComboBox { background:#222a3c; border:1px solid #39445f; padding:8px; border-radius:8px; }
        QLabel#Muted { color:#9aa3b8; }
        """)
        try: self.engine.start()
        except Exception as e: QMessageBox.warning(self, "Аудио", str(e))

    def _build_ui(self):
        central = QWidget(); self.setCentralWidget(central)
        root = QVBoxLayout(central); root.setContentsMargins(22,18,22,18); root.setSpacing(14)
        top = QHBoxLayout()
        brand = QVBoxLayout()
        title = QLabel("SOUNDPAD <span style='color:#a78bfa'>PRO MAX</span>")
        title.setTextFormat(Qt.RichText); title.setStyleSheet("font-size:24pt;font-weight:900;")
        sub = QLabel("ULTIMATE SOUNDBOARD  •  BASS ENGINE  •  LIVE FX"); sub.setObjectName("Muted")
        brand.addWidget(title); brand.addWidget(sub); top.addLayout(brand); top.addStretch()
        self.status = QLabel("● AUDIO ENGINE"); self.status.setStyleSheet("color:#86efac;font-weight:700;")
        top.addWidget(self.status); root.addLayout(top)

        row = QHBoxLayout(); row.setSpacing(14)
        left = QVBoxLayout()
        library_panel = QFrame(); library_panel.setObjectName("Panel")
        lp = QVBoxLayout(library_panel); lp.setContentsMargins(14,14,14,14)
        head = QHBoxLayout(); head.addWidget(QLabel("<b>МОЯ БИБЛИОТЕКА</b>")); head.addStretch()
        add = QPushButton("+ ДОБАВИТЬ ЗВУК"); add.setObjectName("Primary"); add.clicked.connect(self.add_files); head.addWidget(add)
        lp.addLayout(head)
        self.scroll = QScrollArea(); self.scroll.setWidgetResizable(True); self.scroll.setFrameShape(QFrame.NoFrame)
        self.grid_host = QWidget(); self.grid = QGridLayout(self.grid_host); self.grid.setSpacing(10)
        self.scroll.setWidget(self.grid_host); lp.addWidget(self.scroll)
        left.addWidget(library_panel, 1)
        controls_panel = QFrame(); controls_panel.setObjectName("Panel")
        cp = QVBoxLayout(controls_panel); cp.setContentsMargins(14,12,14,12)
        cp.addWidget(QLabel("<b>МАСТЕР-УПРАВЛЕНИЕ</b>"))
        self.master_slider, self.master_val = self.add_slider(cp, "Общая громкость", 0, 150, 80, "%", lambda v: setattr(self.engine,"master",v/100))
        self.output = QComboBox(); cp.addWidget(QLabel("Устройство вывода")); cp.addWidget(self.output)
        self.output.currentIndexChanged.connect(self.change_device)
        buttons = QHBoxLayout()
        stop = QPushButton("■  STOP ALL"); stop.clicked.connect(lambda: self.engine.active.clear())
        refresh = QPushButton("↻ Обновить устройства"); refresh.clicked.connect(self.refresh_devices)
        buttons.addWidget(stop); buttons.addWidget(refresh); cp.addLayout(buttons)
        left.addWidget(controls_panel)
        row.addLayout(left, 3)

        fx_panel = QFrame(); fx_panel.setObjectName("Panel")
        fx = QVBoxLayout(fx_panel); fx.setContentsMargins(16,16,16,16); fx.setSpacing(10)
        fx.addWidget(QLabel("<b>⚡ BASS & FX LAB</b>"))
        note = QLabel("Мощная обработка в реальном времени"); note.setObjectName("Muted"); fx.addWidget(note)
        self.bass_slider, _ = self.add_slider(fx, "BASS BOOST", 0, 300, 100, "%", lambda v: setattr(self.engine,"bass",v/100))
        self.sub_slider, _ = self.add_slider(fx, "SUB BASS (ниже 55 Hz)", 0, 300, 100, "%", lambda v: setattr(self.engine,"sub",v/100))
        self.dist_slider, _ = self.add_slider(fx, "DISTORTION / DRIVE", 0, 100, 0, "%", lambda v: setattr(self.engine,"dist",v/100))
        fx.addWidget(QLabel("<b>ПРЕСЕТЫ</b>"))
        presets = [("Чистый",1,1,0),("Клубный бас",1.8,1.5,0.08),("ULTRA BASS",2.7,2.4,0.12),("Грязный 808",2.2,2.8,0.48)]
        for name,b,s,d in presets:
            btn=QPushButton(name); btn.clicked.connect(lambda checked=False, bb=b,ss=s,dd=d:self.apply_preset(bb,ss,dd)); fx.addWidget(btn)
        fx.addStretch()
        warning = QLabel("⚠ Сильный бас и высокая громкость могут повредить динамики и слух. Начинай с низкого уровня."); warning.setWordWrap(True); warning.setStyleSheet("color:#fbbf24;font-size:9pt;")
        fx.addWidget(warning)
        row.addWidget(fx_panel, 1)
        root.addLayout(row,1)
        footer=QLabel("Подсказка: для отправки звуков в Discord/игры выбери виртуальный аудиокабель (например, VB-CABLE) как устройство вывода, а его виртуальный микрофон — как вход в приложении."); footer.setObjectName("Muted"); footer.setWordWrap(True); root.addWidget(footer)

    def add_slider(self, layout, name, mn, mx, val, suffix, callback):
        labelrow=QHBoxLayout(); lab=QLabel(name); value=QLabel(f"{val}{suffix}"); value.setStyleSheet("color:#c4b5fd;font-weight:700;")
        labelrow.addWidget(lab); labelrow.addStretch(); labelrow.addWidget(value); layout.addLayout(labelrow)
        slider=QSlider(Qt.Horizontal); slider.setRange(mn,mx); slider.setValue(val)
        slider.valueChanged.connect(lambda v: (value.setText(f"{v}{suffix}"),callback(v)))
        layout.addWidget(slider)
        return slider,value

    def add_files(self):
        paths,_=QFileDialog.getOpenFileNames(self,"Добавить аудиофайлы","","Audio (*.wav *.flac *.ogg *.aiff *.aif *.mp3)")
        for p in paths:
            try:
                data,sr=load_audio(p); key=str(Path(p).resolve())
                self.engine.clips[key]=(data,sr)
                self.library.append({"path":key,"name":Path(p).stem})
            except Exception as e: QMessageBox.warning(self,"Не удалось загрузить",f"{p}\n{e}")
        self._save_library(); self._render_library()

    def _render_library(self):
        while self.grid.count():
            item=self.grid.takeAt(0)
            if item.widget(): item.widget().deleteLater()
        self.buttons={}
        for i,item in enumerate(self.library):
            key=item["path"]
            btn=QPushButton("▶  "+item["name"]+"\n     "+Path(key).suffix.upper().replace(".",""))
            btn.setObjectName("Clip"); btn.clicked.connect(lambda checked=False,k=key:self.engine.play(k))
            self.grid.addWidget(btn,i//3,i%3); self.buttons[key]=btn
        self.grid.setRowStretch((len(self.library)+2)//3,1)

    def _load_library(self):
        if LIBRARY_FILE.exists():
            try:
                self.library=json.loads(LIBRARY_FILE.read_text(encoding="utf-8"))
                for item in self.library:
                    p=item["path"]
                    if os.path.exists(p):
                        try: self.engine.clips[p]=load_audio(p)
                        except Exception: pass
            except Exception: self.library=[]
        self._render_library()

    def _save_library(self):
        LIBRARY_FILE.write_text(json.dumps(self.library,ensure_ascii=False,indent=2),encoding="utf-8")

    def refresh_devices(self):
        current=self.output.currentData() if self.output.count() else None
        self.output.blockSignals(True); self.output.clear()
        try:
            for idx,name in self.engine.devices(): self.output.addItem(name,idx)
            if current is not None:
                pos=self.output.findData(current)
                if pos>=0:self.output.setCurrentIndex(pos)
        except Exception as e: self.status.setText("● AUDIO ERROR"); self.status.setStyleSheet("color:#f87171;")
        self.output.blockSignals(False)
        self.change_device(self.output.currentIndex())

    def change_device(self,index):
        if index<0:return
        self.engine.device=self.output.currentData()
        was=self.engine.running
        if was:self.engine.stop()
        try:
            self.engine.start(); self.status.setText("● AUDIO ENGINE READY"); self.status.setStyleSheet("color:#86efac;font-weight:700;")
        except Exception as e:
            self.status.setText("● AUDIO ERROR"); self.status.setStyleSheet("color:#f87171;")

    def apply_preset(self,b,s,d):
        self.bass_slider.setValue(int(b*100)); self.sub_slider.setValue(int(s*100)); self.dist_slider.setValue(int(d*100))

    def closeEvent(self,event):
        self.engine.stop(); self._save_library(); event.accept()

if __name__=="__main__":
    app=QApplication(sys.argv)
    w=MainWindow(); w.show()
    sys.exit(app.exec())
