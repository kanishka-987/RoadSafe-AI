# RoadSafe AI
## Intelligent Road Signage and Driver Safety Assessment System

**AI-powered road infrastructure inspection and driver safety assessment platform**

**Version:** 1.1.0  
**Release:** Proof of Concept (PoC)  
**Platform:** Windows | Python 3.11 | CPU-compatible  
**Repository:** https://github.com/kanishka-987/RoadSafe-AI

---

# 1. Project Overview

RoadSafe AI is a computer-vision-based road infrastructure inspection platform designed for highway inspection teams, road infrastructure authorities, and construction contractors.

The system uses AI-powered traffic sign detection and intelligent image and video analysis to identify potential road signage deficiencies, assess visibility and obstruction, compare detected signage against expected sign inventories, and prioritise road safety inspection findings.

Unlike conventional navigation applications, RoadSafe AI is not designed to provide turn-by-turn directions. It is an inspection and decision-support system that helps road authorities systematically assess signage conditions and maintain evidence-backed inspection records.

The platform combines computer vision, image processing, rule-based assessment, risk prioritisation, geographical visualisation, and inspector verification into one integrated workflow.

### Current Project Status

**Proof-of-Concept Release (v1.1.0)**

- Modular road inspection processing pipeline.
- 12-page Streamlit inspector dashboard.
- CPU-compatible YOLOv8n traffic sign detection model.
- 5 trained classes out of 12 configured classes.
- Multi-scale, horizon zoom, and smart tiled detection modes.
- Video frame extraction and analysis using OpenCV.
- Visibility, condition, and obstruction assessment.
- Inventory-based missing-sign assessment.
- Conditional warning-distance assessment.
- Risk prioritisation and corrective-action recommendations.
- SQLite persistence with version 2 schema and inspector verification.
- Six-section ReportLab PDF reports.
- CSV exports.
- SHA-256 deduplicated evidence storage.
- Interactive PyDeck geographical mapping.
- 10 curated synthetic demonstration videos.
- 101 automated Pytest checks passing.
- No broken requirements reported by `pip check`.

---

# 2. Theme and Problem Statement

### Primary Hackathon Theme

**Safer Speeds on Rural Roads and Highways**

### Supporting Area

Intelligent Road Infrastructure Inspection and Traffic Signage Safety Assessment.

### Problem Definition

Manual road signage inspections across highways, urban roads, and construction zones are time-consuming, inconsistent, and difficult to document at scale.

Traffic signs that are damaged, faded, obstructed, poorly visible, or potentially missing can reduce the effectiveness of road warnings and compromise road safety.

Traditional inspection workflows often depend on manual observations and separate documentation processes. This makes it difficult to maintain consistent inspection records, compare expected and observed signage, and prioritise corrective maintenance.

There is a need for a lightweight, reproducible, and evidence-based inspection platform that can analyse road images and videos and assist inspection teams in identifying potential signage deficiencies.

### Proposed Solution

RoadSafe AI addresses this problem by providing an AI-assisted road inspection workflow that:

1. Detects supported traffic sign categories from road images and videos.
2. Evaluates sign visibility and image-quality indicators.
3. Identifies possible visual obstructions around detected signs.
4. Compares inspection evidence against expected sign inventories.
5. Assesses warning-distance adequacy when valid measurement data is available.
6. Prioritises identified deficiencies through transparent risk scoring.
7. Allows inspectors to review and verify AI-generated findings.
8. Generates structured inspection reports with supporting evidence.

The system is intended to assist human inspection teams. It does not replace professional road-safety assessments or official engineering inspections.

---

# 3. Solution Overview

RoadSafe AI transforms road inspection media into structured, reviewable inspection information.

### What the System Does

| Capability | Description |
|---|---|
| Traffic Sign Detection | Detects supported traffic sign classes using YOLOv8n. |
| Video Processing | Extracts and validates frames from uploaded road videos. |
| Visibility Assessment | Evaluates brightness, contrast, blur, sharpness, and related visual indicators. |
| Obstruction Analysis | Identifies possible sign obstruction using spatial overlap and foliage-analysis techniques. |
| Missing Sign Assessment | Compares observed signs against expected inventory information with coverage safeguards. |
| Warning-Distance Assessment | Evaluates warning distance when suitable calibration or ground-truth measurements exist. |
| Risk Assessment | Prioritises potential deficiencies using explainable scoring. |
| Inspector Verification | Allows inspectors to confirm, reject, or leave findings pending verification. |
| Reporting | Generates PDF and CSV inspection records. |
| Geographical Mapping | Displays inspection information through interactive PyDeck maps. |

### Intended Users

- Highway inspection teams.
- Road infrastructure authorities.
- Road maintenance departments.
- Construction and infrastructure contractors.
- Road safety assessment teams.

---

# 4. How RoadSafe AI Works

The system follows an integrated road inspection pipeline.

### End-to-End Workflow

**1. Create Inspection**

The inspector starts a new inspection and enters road details, segment information, location, organisation, and inspection notes.

**2. Upload Road Media**

The inspector uploads a road image or video. Optional GPS coordinates and expected sign inventory information can also be provided.

**3. Video Frame Processing**

OpenCV processes the uploaded video using configurable frame sampling, quality checks, and memory-bounded extraction.

**4. Traffic Sign Detection**

The YOLOv8n model identifies supported traffic sign classes in the extracted frames or uploaded images.

**5. Visibility and Condition Assessment**

Image-processing techniques evaluate visual indicators such as brightness, contrast, blur, sharpness, saturation, and possible fading or glare.

**6. Obstruction Analysis**

Spatial overlap, boundary analysis, and foliage masking are used to assess possible visual obstruction around detected signs.

**7. Missing Sign Assessment**

The system compares inspection evidence with the expected road sign inventory. Multi-frame coverage safeguards help prevent a sign from being declared missing merely because it was not detected in one frame.

**8. Warning-Distance Assessment**

Warning-distance calculations are performed only when suitable ground-truth, camera calibration, stereo, or verified GPS/IMU measurements are available.

**9. Risk Prioritisation**

Identified deficiencies are assigned transparent risk-priority scores and conditional corrective-action recommendations.

**10. Inspector Verification**

The inspector reviews the evidence and records YES, NO, or Pending verification.

**11. Report Generation**

The system saves inspection records and generates PDF and CSV reports for further review and maintenance planning.

### Important Assessment Principles

An AI detection result is not automatically treated as a confirmed road deficiency.

For example:

- No detection in one frame does not prove that a sign is missing.
- An obscured sign should not automatically be classified as a missing sign.
- Pixel distances are not converted directly into metres.
- AI-generated findings require appropriate evidence and inspector review.

---

# 5. Technical Approach and Architecture

RoadSafe AI uses a modular architecture that separates detection, processing, assessment, persistence, and presentation.

### Architecture Components

| Component | Technology | Responsibility |
|---|---|---|
| Application Interface | Streamlit | Inspector dashboard and workflows |
| Object Detection | Ultralytics YOLOv8n | Traffic sign detection |
| Image and Video Processing | OpenCV | Frame extraction and image processing |
| Numerical Processing | NumPy | Image metrics and calculations |
| Data Handling | Pandas | Inventory and inspection data |
| Configuration | Python, YAML | Runtime settings and model configuration |
| Persistence | SQLite | Inspection records and verification |
| PDF Reporting | ReportLab | Structured inspection reports |
| Geographical Visualisation | PyDeck | Interactive inspection maps |
| Testing | Pytest | Automated validation |

### Project Architecture

```text
RoadSafe AI/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
│
├── config/
│   ├── __init__.py
│   ├── settings.py
│   └── sign_classes.py
│
├── modules/
│   ├── __init__.py
│   ├── detection/
│   ├── video_processing/
│   ├── visibility/
│   ├── obstruction/
│   ├── missing_sign/
│   ├── distance_assessment/
│   ├── risk_assessment/
│   └── reporting/
│
├── dashboard/
│   ├── __init__.py
│   └── components/
│       ├── layout.py
│       ├── theme.py
│       ├── sample_library.py
│       ├── views.py
│       └── workspace_views.py
│
├── data/
│   ├── inventory/
│   ├── sample/
│   └── traffic_signs/
│
├── models/
│   ├── weights/
│   │   └── roadsafe_yolov8n.pt
│   └── model_config/
│
├── scripts/
├── docs/
├── utils/
└── tests/
```

---

# 6. Core Features

### 6.1 AI Traffic Sign Detection

- YOLOv8n-based object detection.
- Supports five currently trained traffic sign classes.
- Multi-scale detection.
- Horizon zoom detection.
- Smart tiled detection.
- Configurable confidence thresholds.

### 6.2 Visibility and Condition Assessment

- Brightness evaluation.
- Contrast evaluation.
- Blur and sharpness analysis.
- Visual quality indicators.
- Potential fading and glare indicators.

### 6.3 Obstruction Assessment

- Possible foliage obstruction analysis.
- Spatial overlap assessment.
- Boundary-based visual analysis.
- Evidence-based inspection findings.

### 6.4 Missing Sign Intelligence

- Expected sign inventory comparison.
- Multi-frame inspection coverage safeguards.
- Distinction between missing and obscured signs.
- Inspector verification before treating findings as confirmed.

### 6.5 Warning-Distance Assessment

- Conditional distance assessment.
- Supports measurement-based evaluation when suitable calibration or ground-truth data is available.
- Avoids presenting uncalibrated pixel measurements as real-world distances.

### 6.6 Risk Prioritisation

- Transparent risk-priority scoring.
- Finding categorisation.
- Corrective-action recommendations.
- Inspection urgency support.

### 6.7 Inspection Management

- Inspection creation and storage.
- Inspection history.
- Evidence management.
- Inspector feedback and verification.
- PDF and CSV report generation.

### 6.8 Geographical Visualisation

- Interactive PyDeck map.
- Inspection location visualisation.
- Geographical inspection records.

---

# 7. Dataset and Model Information

### Model Information

| Parameter | Details |
|---|---|
| Model | YOLOv8n |
| Framework | Ultralytics |
| Model File | roadsafe_yolov8n.pt |
| Model Size | Approximately 6.16 MB |
| Execution | CPU-compatible |
| Configured Classes | 12 |
| Currently Trained Classes | 5 |

### Currently Trained Classes

1. Sharp Curve
2. Steep Descent
3. Uneven Road
4. Speed Limit
5. No Overtaking

### Configured but Not Yet Trained Classes

1. Narrow Bridge
2. Road Narrows
3. Slippery Road
4. Pedestrian Crossing
5. School Ahead
6. Crossroad
7. No Entry

The seven additional classes are configured but do not currently have trained model weights. They should not be represented as fully supported detection classes.

### Dataset Information

The project uses an Indian Expressway Traffic Sign Dataset.

**Dataset source:** Boggartfly – Indian Expressway Traffic Sign Dataset.

The dataset is used for traffic sign detection experimentation and model development.

Training, validation, and test data are organised into separate splits to support evaluation.

The repository includes selected project assets and demonstration samples. Large raw datasets and unnecessary training files are excluded from the Git repository.

Dataset attribution and licensing information should be respected when redistributing or using the source dataset.

---

# 8. Model Evaluation and Results

The current proof of concept has undergone model evaluation and automated software testing.

### Detection Evaluation

The reported multi-scale evaluation achieved an F1 score of approximately **0.706** under the evaluated configuration.

Additional evaluation observations:

- Detection performance varies with sign distance and image quality.
- Nearby sign detection performed better than distant sign detection in the evaluated samples.
- Confidence thresholds affect precision and recall.
- Multi-scale inference helps improve detection across different sign sizes.

These results represent the evaluated dataset and experimental conditions. They should not be interpreted as guaranteed real-world detection accuracy.

### Software Validation

| Validation | Result |
|---|---|
| Automated Pytest Suite | 101 passed |
| Dependency Validation | No broken requirements |
| YAML Configuration Validation | 9/9 passed |
| Dashboard Rendering Test | Passed |
| Application Test Suite | Passed |

Testing results represent the current proof-of-concept implementation and do not establish production-level road safety accuracy.

---

# 9. Software and Cost Information

RoadSafe AI is a software-based proof of concept designed to operate on a standard Windows computer.

| Component | Technology | Cost Information |
|---|---|---|
| Programming Language | Python 3.11 | Open-source |
| Dashboard | Streamlit | Open-source |
| Object Detection | Ultralytics YOLOv8n | Check applicable licensing terms |
| Image Processing | OpenCV | Open-source |
| Numerical Processing | NumPy | Open-source |
| Data Processing | Pandas | Open-source |
| Database | SQLite | Open-source |
| PDF Generation | ReportLab | Open-source |
| Map Visualisation | PyDeck | Open-source |
| Testing | Pytest | Open-source |

**Hardware requirements:**

- Windows-compatible computer.
- Python 3.11.
- CPU-compatible execution.
- No dedicated GPU required for the current PoC.

Actual operating costs may vary depending on hardware, storage, deployment, and future integrations.

---

# 10. Installation and Setup

### Prerequisites

- Windows 10 or Windows 11.
- Python 3.11.
- Git.
- Internet connection for initial dependency installation.

### Step 1: Clone the Repository

```bash
git clone https://github.com/kanishka-987/RoadSafe-AI.git
```

### Step 2: Navigate to the Project Directory

```bash
cd RoadSafe-AI
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Environment

```bash
venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
streamlit run app.py
```

The application should open in the browser using the local Streamlit address displayed in the terminal.

---

# 11. Running the Application

After launching RoadSafe AI:

1. Open the Streamlit dashboard.
2. Navigate to the inspection workspace.
3. Create a new inspection.
4. Enter road and segment information.
5. Upload a road image or video.
6. Select the required assessment workflow.
7. Run the analysis.
8. Review detection results and evidence.
9. Verify or reject findings as appropriate.
10. Save the inspection.
11. Generate PDF or CSV reports.
12. Review inspection history and geographical information.

### Demonstration Scenarios

The project includes 10 curated synthetic demonstration videos.

These videos are intended to demonstrate the inspection workflow and selected visual scenarios. Synthetic demonstration data should not be treated as real-world validation evidence.

---

# 12. Testing and Validation

The project includes automated tests covering important application and processing components.

### Test Results

- 101 automated Pytest checks passed.
- Dependency validation completed with no broken requirements.
- 9 out of 9 project YAML files passed configuration parity validation.
- Dashboard rendering tests passed.
- Application test suite passed.

### Run Tests

```bash
pytest
```

### Check Dependencies

```bash
pip check
```

Testing results apply to the current project version and tested environment.

Manual browser testing, additional real-world road trials, and broader field validation are still required before production deployment.

---

# 13. Limitations and Responsible Use

RoadSafe AI is currently a proof-of-concept inspection support system.

The following limitations must be considered:

1. Only five of the twelve configured traffic sign classes currently have trained model weights.
2. Detection performance can vary with lighting, distance, camera angle, blur, and occlusion.
3. Obstruction analysis uses image-processing and spatial-overlap techniques rather than a dedicated trained obstruction segmentation model.
4. Visibility and condition assessment uses visual heuristics and does not constitute a certified physical sign-condition assessment.
5. Missing-sign assessment depends on expected inventory information and sufficient inspection coverage.
6. Warning-distance assessment requires suitable calibration or verified measurement data.
7. Current warning-distance thresholds are illustrative and are not official IRC or MoRTH standards.
8. Risk scores represent inspection prioritisation and must not be interpreted as crash probabilities.
9. Inspector verification is required before treating AI-generated findings as confirmed deficiencies.
10. The current system has not been established as a certified road engineering or regulatory compliance tool.

RoadSafe AI is designed to support human decision-making, not replace qualified road inspectors or official safety assessments.

---

# 14. Documentation

Additional project documentation is available in the `docs/` directory.

It includes technical reports, implementation notes, model evaluation information, validation records, and development documentation.

Refer to the documentation directory for further details about individual processing components and project validation.

---

# 15. Project Repository

**GitHub Repository:**

https://github.com/kanishka-987/RoadSafe-AI

The repository contains:

- Application source code.
- Dashboard components.
- Processing modules.
- Model configuration and available trained weights.
- Selected demonstration assets.
- Automated tests.
- Documentation.
- Dependency requirements.
- Setup instructions.

Large raw datasets, local databases, temporary outputs, and unnecessary development files are excluded from the repository.

---

# 16. Hackathon Submission Structure

The complete submission package is organised as follows:

```text
RoadSafe_AI_Submission/
│
├── 01_Idea_Description/
│   └── RoadSafe_AI_Idea.pdf
│
├── 02_Pitch_Deck/
│   └── RoadSafe_AI_Pitch.pdf
│
├── 03_Source_Code/
│   └── RoadSafe-AI/
│
├── 04_Demo_Video/
│   └── RoadSafe_AI_Demo.mp4
│
└── 05_Test_Results/
    ├── Test_Screenshots/
    ├── Model_Metrics/
    ├── Sample_PDF_Reports/
    ├── CSV_Examples/
    └── Validation_Reports/
```

The source-code repository is maintained separately on GitHub.

---

# 17. Demo Video and Pitch Deck

### Project Demonstration

Watch the RoadSafe AI demonstration video to understand the application workflow and its major capabilities.

**[▶ Watch RoadSafe AI Demo Video](https://drive.google.com/file/d/11hsKi0jByAnQZdWWCkJZ8JEL6bi-hKq1/view?usp=drivesdk)**

### Pitch Deck

View the project presentation for the problem statement, proposed solution, architecture, features, and expected impact.

**[View RoadSafe AI Pitch Deck](https://drive.google.com/file/d/1dG1UvKJvs7Ye94ryqEJIgkYT4pu7UAL4/view?usp=sharing)**

---

# 18. Future Scope

Potential future improvements include:

- Training additional Indian traffic sign classes.
- Expanding the dataset with diverse real-world road conditions.
- Improving obstruction detection using dedicated segmentation models.
- Integrating camera calibration for reliable distance estimation.
- Supporting additional road inspection datasets.
- Improving detection performance for distant and partially obscured signs.
- Integrating GPS-enabled inspection devices.
- Developing automated maintenance tracking workflows.
- Deploying the platform for large-scale highway inspection operations.

---

# 19. Conclusion

RoadSafe AI demonstrates how computer vision and intelligent image analysis can support road infrastructure inspection and traffic signage assessment.

By combining traffic sign detection, visibility analysis, obstruction assessment, inventory-based missing-sign intelligence, risk prioritisation, inspector verification, and evidence-based reporting, the platform provides a structured approach to identifying potential road signage deficiencies.

The project aims to make road inspections more systematic, traceable, and data-driven while keeping human verification central to safety-related decisions.

**RoadSafe AI — Making Road Infrastructure Inspections Smarter, More Structured, and Evidence-Based.**
