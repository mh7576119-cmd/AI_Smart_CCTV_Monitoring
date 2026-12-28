import sys, os, json, csv, time
from pathlib import Path
from datetime import datetime
import cv2
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QVBoxLayout,QHBoxLayout,
 QLabel,QPushButton,QFrame,QComboBox,QSpinBox,QCheckBox,QTableWidget,QTableWidgetItem,
 QHeaderView,QMessageBox,QFileDialog,QLineEdit,QFormLayout,QDialog,QDoubleSpinBox)

APP="AI Smart CCTV Monitoring"
ROOT=Path.home()/"AI_Smart_CCTV_Monitoring"
EVENTS=ROOT/"events"; RECORDINGS=ROOT/"recordings"; CONFIG=ROOT/"config.json"
for p in (ROOT,EVENTS,RECORDINGS): p.mkdir(exist_ok=True)

try:
    from ultralytics import YOLO
except Exception:
    YOLO=None

PERSON=0
VEHICLES={2,3,5,7}  # COCO: car, motorcycle, bus, truck
NAMES={0:"Person",2:"Car",3:"Motorcycle",5:"Bus",7:"Truck"}

def load_config():
    default={"camera":0,"confidence":0.45,"model":"yolov8n.pt","zone":[[0.58,0.18],[0.96,0.18],[0.96,0.92],[0.58,0.92]],"record_seconds":12}
    if CONFIG.exists():
        try:
            d=json.loads(CONFIG.read_text(encoding="utf-8")); default.update(d)
        except Exception: pass
    CONFIG.write_text(json.dumps(default,indent=2),encoding="utf-8")
    return default

class ZoneDialog(QDialog):
    def __init__(self,parent):
        super().__init__(parent); self.setWindowTitle("Restricted zone settings")
        f=QFormLayout(self)
        self.x1=QDoubleSpinBox(); self.x1.setRange(0,1); self.x1.setSingleStep(.01); self.x1.setValue(.58)
        self.y1=QDoubleSpinBox(); self.y1.setRange(0,1); self.y1.setSingleStep(.01); self.y1.setValue(.18)
        self.x2=QDoubleSpinBox(); self.x2.setRange(0,1); self.x2.setSingleStep(.01); self.x2.setValue(.96)
        self.y2=QDoubleSpinBox(); self.y2.setRange(0,1); self.y2.setSingleStep(.01); self.y2.setValue(.92)
        for n,w in [("Left",self.x1),("Top",self.y1),("Right",self.x2),("Bottom",self.y2)]: f.addRow(n,w)
        b=QPushButton("Save zone"); b.clicked.connect(self.accept); f.addRow(b)
    def points(self): return [[self.x1.value(),self.y1.value()],[self.x2.value(),self.y1.value()],[self.x2.value(),self.y2.value()],[self.x1.value(),self.y2.value()]]

class CCTV(QMainWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle(APP); self.resize(1280,820); self.setMinimumSize(1050,680)
        self.cfg=load_config(); self.cap=None; self.model=None; self.record_writer=None; self.record_path=None
        self.record_until=0; self.last_event=0; self.frame=None; self.events=[]
        root=QWidget(); self.setCentralWidget(root); outer=QHBoxLayout(root); outer.setContentsMargins(0,0,0,0)
        side=QFrame(); side.setObjectName("sidebar"); side.setFixedWidth(230); sv=QVBoxLayout(side)
        brand=QLabel("◉  CCTV AI"); brand.setObjectName("brand"); sv.addWidget(brand)
        tagline=QLabel("SMART SECURITY CENTER"); tagline.setObjectName("tagline"); sv.addWidget(tagline)
        self.status=QLabel("● CAMERA OFFLINE"); self.status.setObjectName("offline"); sv.addWidget(self.status)
        for text,fn in [("Start camera",self.start_camera),("Stop camera",self.stop_camera),("Restricted zone",self.edit_zone),("Open recordings",self.open_recordings),("Export event log",self.export_events)]:
            b=QPushButton(text); b.setObjectName("nav"); b.clicked.connect(fn); sv.addWidget(b)
        sv.addStretch()
        self.ai_status=QLabel("AI MODEL: NOT LOADED"); self.ai_status.setObjectName("tagline"); sv.addWidget(self.ai_status)
        main=QVBoxLayout(); main.setContentsMargins(24,20,24,20); main.setSpacing(13)
        title=QLabel("Live Monitoring"); title.setObjectName("title"); main.addWidget(title)
        desc=QLabel("Local camera monitoring • Person and vehicle detection • Event evidence"); desc.setObjectName("muted"); main.addWidget(desc)
        controls=QHBoxLayout()
        self.camera=QComboBox(); self.camera.addItems(["Camera 0","Camera 1","Camera 2","Camera 3"]); self.camera.setCurrentIndex(int(self.cfg["camera"]))
        self.conf=QDoubleSpinBox(); self.conf.setRange(.1,.95); self.conf.setSingleStep(.05); self.conf.setValue(float(self.cfg["confidence"]))
        self.record_check=QCheckBox("Record detected events"); self.record_check.setChecked(True)
        start=QPushButton("▶ Start"); start.clicked.connect(self.start_camera)
        stop=QPushButton("■ Stop"); stop.setObjectName("secondary"); stop.clicked.connect(self.stop_camera)
        controls.addWidget(QLabel("Source")); controls.addWidget(self.camera); controls.addWidget(QLabel("Confidence")); controls.addWidget(self.conf); controls.addWidget(self.record_check); controls.addStretch(); controls.addWidget(start); controls.addWidget(stop)
        main.addLayout(controls)
        self.video=QLabel("Camera preview will appear here"); self.video.setObjectName("video"); self.video.setAlignment(Qt.AlignCenter); self.video.setMinimumHeight(390); main.addWidget(self.video,3)
        metrics=QHBoxLayout()
        self.person_card=self.metric("PERSONS","0"); self.vehicle_card=self.metric("VEHICLES","0"); self.event_card=self.metric("ALERTS TODAY","0"); self.rec_card=self.metric("RECORDING","OFF")
        for w in [self.person_card,self.vehicle_card,self.event_card,self.rec_card]: metrics.addWidget(w)
        main.addLayout(metrics)
        evtitle=QLabel("Recent security events"); evtitle.setObjectName("section"); main.addWidget(evtitle)
        self.table=QTableWidget(0,4); self.table.setHorizontalHeaderLabels(["Time","Event","Confidence","Evidence"]); self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch); self.table.verticalHeader().setVisible(False); self.table.setEditTriggers(QTableWidget.NoEditTriggers); self.table.setAlternatingRowColors(True); main.addWidget(self.table,2)
        outer.addWidget(side); container=QWidget(); container.setLayout(main); outer.addWidget(container,1)
        self.timer=QTimer(); self.timer.timeout.connect(self.process_frame); self.timer.start(35)
        self.apply_style()
        if YOLO is None: self.ai_status.setText("AI MODEL: INSTALL ultralytics")
        else: self.ai_status.setText("AI MODEL: READY TO LOAD")
    def metric(self,name,value):
        f=QFrame(); f.setObjectName("metric"); l=QVBoxLayout(f); a=QLabel(name); a.setObjectName("metricTitle"); b=QLabel(value); b.setObjectName("metricValue"); l.addWidget(a); l.addWidget(b); f.value=b; return f
    def update_metric(self,card,value): card.value.setText(str(value))
    def start_camera(self):
        if self.cap is not None: return
        idx=self.camera.currentIndex(); self.cfg["camera"]=idx; self.cfg["confidence"]=self.conf.value()
        CONFIG.write_text(json.dumps(self.cfg,indent=2),encoding="utf-8")
        self.cap=cv2.VideoCapture(idx)
        if not self.cap.isOpened():
            self.cap.release(); self.cap=None; QMessageBox.critical(self,"Camera error",f"Cannot open camera {idx}. Check camera permission or connection."); return
        self.status.setText("● CAMERA ONLINE"); self.status.setObjectName("online"); self.status.style().unpolish(self.status); self.status.style().polish(self.status)
        if YOLO:
            try:
                if self.model is None: self.model=YOLO(self.cfg.get("model","yolov8n.pt"))
                self.ai_status.setText("AI MODEL: YOLO ACTIVE")
            except Exception as e:
                self.model=None; self.ai_status.setText("AI MODEL: LOAD FAILED")
                QMessageBox.warning(self,"AI model unavailable",f"Could not load YOLO model.\n{e}\nCamera preview will work without AI detection.")
        else:
            QMessageBox.information(self,"Install AI model","Camera preview is available. For person/vehicle AI detection, install requirements including ultralytics and ensure the model file can be downloaded.")
    def stop_camera(self):
        if self.cap:
            self.cap.release(); self.cap=None
        self.finish_recording(); self.video.setText("Camera stopped"); self.video.setPixmap(QPixmap())
        self.status.setText("● CAMERA OFFLINE"); self.status.setObjectName("offline"); self.status.style().unpolish(self.status); self.status.style().polish(self.status)
        self.update_metric(self.rec_card,"OFF")
    def point_in_zone(self,x,y,w,h):
        pts=self.cfg["zone"]; x1=int(pts[0][0]*w); y1=int(pts[0][1]*h); x2=int(pts[2][0]*w); y2=int(pts[2][1]*h)
        return x1<=x<=x2 and y1<=y<=y2, (x1,y1,x2,y2)
    def process_frame(self):
        if not self.cap: return
        ok,frame=self.cap.read()
        if not ok: return
        h,w=frame.shape[:2]; persons=vehicles=0; detected=[]; intrusion=False
        zone,_=self.point_in_zone(0,0,w,h)
        if self.model:
            try:
                results=self.model.predict(frame,conf=self.conf.value(),classes=[0,2,3,5,7],verbose=False)
                for box in results[0].boxes:
                    cls=int(box.cls[0]); conf=float(box.conf[0]); x1,y1,x2,y2=map(int,box.xyxy[0].tolist())
                    name=NAMES.get(cls,"Object")
                    if cls==PERSON: persons+=1
                    else: vehicles+=1
                    cx=(x1+x2)//2; cy=(y1+y2)//2
                    inside,rect=self.point_in_zone(cx,cy,w,h)
                    if inside: intrusion=True
                    color=(40,180,90) if not inside else (30,50,230)
                    cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
                    cv2.putText(frame,f"{name} {conf:.0%}",(x1,max(22,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,.6,color,2)
                    detected.append((name,conf,inside))
            except Exception as e:
                self.ai_status.setText("AI MODEL: INFERENCE ERROR")
        # Draw configured restricted rectangle
        _,(zx1,zy1,zx2,zy2)=self.point_in_zone(0,0,w,h)
        cv2.rectangle(frame,(zx1,zy1),(zx2,zy2),(0,165,255),2)
        cv2.putText(frame,"RESTRICTED AREA",(zx1+5,max(20,zy1-8)),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,165,255),2)
        if intrusion:
            cv2.putText(frame,"INTRUSION ALERT",(20,40),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),3)
            if time.time()-self.last_event>5:
                self.add_event("Restricted-zone intrusion",max([x[1] for x in detected if x[2]] or [0]),frame); self.last_event=time.time()
        elif detected and time.time()-self.last_event>15:
            kinds=", ".join(sorted(set(x[0] for x in detected)))
            self.add_event("Detected: "+kinds,max(x[1] for x in detected),frame); self.last_event=time.time()
        if detected and self.record_check.isChecked():
            self.start_recording(frame)
        if self.record_writer and time.time()>self.record_until: self.finish_recording()
        if self.record_writer: self.record_writer.write(frame)
        self.update_metric(self.person_card,persons); self.update_metric(self.vehicle_card,vehicles)
        self.update_metric(self.rec_card,"ON" if self.record_writer else "OFF")
        self.frame=frame
        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB); q=QImage(rgb.data,w,h,3*w,QImage.Format_RGB888)
        self.video.setPixmap(QPixmap.fromImage(q).scaled(self.video.size(),Qt.KeepAspectRatio,Qt.SmoothTransformation))
    def add_event(self,label,confidence,frame):
        stamp=datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        img=EVENTS/f"{stamp}.jpg"; cv2.imwrite(str(img),frame)
        with open(EVENTS/"events.csv","a",newline="",encoding="utf-8") as f:
            csv.writer(f).writerow([datetime.now().isoformat(timespec="seconds"),label,f"{confidence:.3f}",str(img)])
        row=self.table.rowCount(); self.table.insertRow(row)
        vals=[datetime.now().strftime("%d-%m-%Y %H:%M:%S"),label,f"{confidence:.0%}",img.name]
        for j,v in enumerate(vals): self.table.setItem(row,j,QTableWidgetItem(str(v)))
        self.table.scrollToBottom()
        self.update_metric(self.event_card,self.table.rowCount())
    def start_recording(self,frame):
        if self.record_writer: self.record_until=time.time()+int(self.cfg.get("record_seconds",12)); return
        h,w=frame.shape[:2]; path=RECORDINGS/(datetime.now().strftime("event_%Y%m%d_%H%M%S")+".mp4")
        writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),20,(w,h))
        if writer.isOpened():
            self.record_writer=writer; self.record_path=path; self.record_until=time.time()+int(self.cfg.get("record_seconds",12))
    def finish_recording(self):
        if self.record_writer:
            self.record_writer.release(); self.record_writer=None
    def edit_zone(self):
        d=ZoneDialog(self)
        z=self.cfg["zone"]; d.x1.setValue(z[0][0]); d.y1.setValue(z[0][1]); d.x2.setValue(z[2][0]); d.y2.setValue(z[2][1])
        if d.exec():
            self.cfg["zone"]=d.points(); CONFIG.write_text(json.dumps(self.cfg,indent=2),encoding="utf-8")
    def open_recordings(self):
        path=str(RECORDINGS)
        if sys.platform.startswith("win"): os.startfile(path)
        elif sys.platform=="darwin": os.system(f'open "{path}"')
        else: os.system(f'xdg-open "{path}"')
    def export_events(self):
        src=EVENTS/"events.csv"
        if not src.exists(): QMessageBox.information(self,"No events","No events have been recorded yet."); return
        path,_=QFileDialog.getSaveFileName(self,"Export events","cctv_events.csv","CSV files (*.csv)")
        if path:
            import shutil; shutil.copy2(src,path); QMessageBox.information(self,"Exported","Event log exported.")
    def closeEvent(self,event):
        self.stop_camera(); event.accept()
    def apply_style(self):
        self.setStyleSheet("""
        QMainWindow,QWidget{background:#f3f6fb;color:#17263d;font-family:'Segoe UI';font-size:13px;}
        #sidebar{background:#17263d;} #brand{color:white;font-size:21px;font-weight:800;padding:22px 12px 4px;}
        #tagline{color:#9fb1c9;font-size:10px;padding:8px 14px;} #offline{color:#ff9b85;padding:12px 14px;font-weight:700;} #online{color:#65d69a;padding:12px 14px;font-weight:700;}
        QPushButton#nav{background:transparent;color:#dce7f5;text-align:left;padding:12px 15px;border:0;border-radius:8px;font-weight:600;} QPushButton#nav:hover{background:#29415f;}
        #title{font-size:28px;font-weight:800;} #muted{color:#718096;} #video{background:#101a29;color:#dce7f5;border-radius:12px;border:1px solid #d8e1ec;}
        #metric{background:white;border:1px solid #e2eaf3;border-radius:12px;padding:12px;} #metricTitle{color:#718096;font-size:10px;font-weight:700;} #metricValue{font-size:23px;font-weight:800;color:#173b70;}
        #section{font-size:17px;font-weight:800;} QPushButton{background:#ef852c;color:white;border:0;border-radius:8px;padding:10px 14px;font-weight:700;} QPushButton#secondary{background:#e6edf6;color:#203653;}
        QComboBox,QDoubleSpinBox{background:white;border:1px solid #d8e1ec;border-radius:7px;padding:7px;} QTableWidget{background:white;alternate-background-color:#f7f9fc;border:1px solid #e2eaf3;border-radius:9px;gridline-color:#edf1f6;}
        QHeaderView::section{background:#eaf0f7;color:#203653;padding:9px;border:0;font-weight:700;}
        """)

def main():
    app=QApplication(sys.argv); win=CCTV(); win.show(); sys.exit(app.exec())
if __name__=="__main__": main()
