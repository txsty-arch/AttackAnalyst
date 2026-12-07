# AttackAnalyst

Objekterkennung von Gebäuden in **Clash of Clans** auf Basis von Screenshots.
Mit einem eigenen, selbst gelabelten Dataset wurde ein **YOLO11**-Modell
trainiert, das 47 Gebäudetypen erkennt und im Bild lokalisiert.

![Erkannte Gebäude](runs/gebaeude_lokal/val_batch0_pred.jpg)

## Ablauf

1. **Datenerhebung** – 31 Screenshots von Basen aufgenommen
2. **Labeling** – Gebäude manuell mit
   [X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling) markiert
   (47 Klassen, siehe `Training/classes.txt`)
3. **Training** – YOLO11s mit Ultralytics, lokal auf der CPU
   (Bildgröße 1280 px, Early Stopping nach 272 Epochen, ca. 4 Stunden)
4. **Auswertung** – Precision, Recall, mAP sowie Konfusionsmatrix
5. **Export** – bestes Modell als ONNX, direkt in X-AnyLabeling nutzbar
   (Download unter [Releases](../../releases))

Das komplette Training ist im Notebook
[`Training/TrainingNotebook.ipynb`](Training/TrainingNotebook.ipynb) dokumentiert.

## Ergebnisse

| Metrik    | Wert |
|-----------|------|
| Precision | 0,91 |
| Recall    | 0,90 |
| mAP50     | 0,95 |
| mAP50-95  | 0,77 |

![Trainingsverlauf](runs/gebaeude_lokal/results.png)

**Einordnung:** Das Dataset ist klein (26 Trainings-, 3 Validierungsbilder).
Die Werte sind daher nur eingeschränkt aussagekräftig – die Validierungsbilder
ähneln den Trainingsbildern stark. Für belastbare Ergebnisse wären deutlich
mehr und vielfältigere Screenshots nötig.

Weitere Auswertungen (Konfusionsmatrix, Precision-Recall-Kurve) liegen in
[`runs/gebaeude_lokal/`](runs/gebaeude_lokal).

## Klassengruppen

In `Training/gruppen.yaml` sind die Klassen zusätzlich in Gruppen eingeteilt
(z. B. *Key Defenses*). So können spätere Auswertungen auf ganze Gruppen
zugreifen, ohne die Daten neu labeln zu müssen.

## Technologien

- Python, Ultralytics YOLO11, OpenCV, NumPy
- Jupyter Notebook
- X-AnyLabeling (Annotation)
- ONNX (Modellexport)

## Projektstruktur

```
├── Training/
│   ├── TrainingNotebook.ipynb   # Training und Auswertung
│   ├── data.yaml                # Dataset-Konfiguration
│   ├── classes.txt              # 47 Klassen
│   ├── gruppen.yaml             # Gruppierung der Klassen
│   ├── images/{train,val}/      # Trainings- und Validierungsbilder
│   └── labels/{train,val}/      # zugehörige Labels (YOLO-Format)
├── daten/GebäudeErkennung/      # Rohdaten mit Annotationen aus X-AnyLabeling
├── runs/gebaeude_lokal/         # Trainingsergebnisse und Diagramme
│   └── weights/                 # trainiertes Modell (best.pt), ONNX unter Releases
└── requirements.txt
```

## Installation & Nutzung

```bash
pip install -r requirements.txt
```

Training erneut ausführen: Notebook `Training/TrainingNotebook.ipynb` öffnen
und die Zellen nacheinander ausführen. Das Basismodell `yolo11s.pt` wird von
Ultralytics automatisch heruntergeladen.

Vorhersage auf einem eigenen Screenshot:

```python
from ultralytics import YOLO

model = YOLO("runs/gebaeude_lokal/weights/best.pt")
model.predict("mein_screenshot.png", save=True)
```

## Ausblick

- Mehr Trainingsdaten für eine belastbarere Auswertung
- Live-Erkennung: Python-Skript, das per OpenCV einen Screenshot aufnimmt und
  erkannte Gebäude direkt auf dem Bildschirm markiert

## Hinweis

Privates Lernprojekt, nicht mit Supercell verbunden.
