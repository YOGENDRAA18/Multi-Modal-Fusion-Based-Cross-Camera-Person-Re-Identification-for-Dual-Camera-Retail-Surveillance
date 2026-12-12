# Multi-Camera Person Tracking and Re-Identification

A computer-vision system for detecting and tracking people in two camera
feeds and associating observations of the same person across cameras
using visual features.

> **Project scope:** This README describes the camera-surveillance /
> cross-camera person re-identification project in
> `cam-surveillance-main`. It is not documentation for AegisFlow.
>
> **Implementation note:** This document reflects the workflow and
> configuration discussed during development. Verify exact model
> checkpoints, routes, dependency versions, and JSON schemas against the
> current source code before publishing.

## 1. Project Overview

The system processes two camera streams independently, detects people,
assigns within-camera track IDs, extracts appearance features, and
compares feature representations across cameras.

The matching stage combines: - **Person Re-Identification (Re-ID):**
deep appearance embeddings. - **Color features:** complementary
clothing/color information. - **Face features:** optional facial
embeddings when a usable face is available.

Reported fusion configuration during testing:

  Feature     Weight
  --------- --------
  Re-ID         0.70
  Color         0.15
  Face          0.15

The reported cross-camera matching threshold is `0.40`. These are
configuration values, not measured accuracy results.

## 2. System Architecture

### 2.1 High-level architecture

The architecture is provided in **plain-text form**, so it remains visible
in GitHub, VS Code, and other Markdown viewers without uploading or
linking to a picture.

```text
                  MULTI-CAMERA PERSON TRACKING SYSTEM
                  ===================================

   CAMERA 1 VIDEO                              CAMERA 2 VIDEO
         |                                           |
         v                                           v
   Frame Extraction                            Frame Extraction
         |                                           |
         v                                           v
   YOLO Person Detection                        YOLO Person Detection
         |                                           |
         v                                           v
   DeepSORT Tracking                            DeepSORT Tracking
         |                                           |
         v                                           v
   Person Crops +                               Person Crops +
   Local Track IDs                              Local Track IDs
         |                                           |
         v                                           v
   Feature Extraction                           Feature Extraction
   - Re-ID embeddings                           - Re-ID embeddings
   - Color features                              - Color features
   - Optional face features                     - Optional face features
         |                                           |
         v                                           v
   CAMERA 1 FEATURE STORE                       CAMERA 2 FEATURE STORE
         |                                           |
         +-------------------+-----------------------+
                             |
                             v
                  CROSS-CAMERA COMPARISON
                             |
                             v
                    WEIGHTED FEATURE FUSION
                  Re-ID: 0.70 | Color: 0.15
                       Face: 0.15
                             |
                             v
                 THRESHOLD-BASED MATCHING
                             |
                             v
                CROSS-CAMERA IDENTITY RESULTS
                             |
                 +-----------+-----------+
                 |                       |
                 v                       v
           Web Application          Session JSON Export
                                         |
                                         v
                                  Offline Evaluation
                                  (Precision, Recall,
                                   F1, Rank-1, etc.)

   Note: DeepSORT track IDs are local to each camera. The same numeric
   track ID in Camera 1 and Camera 2 does not automatically mean it is
   the same person.
```

GitHub also supports Mermaid diagrams. The following version may render
as a visual flowchart on GitHub; the plain-text diagram above is the
fallback for Markdown viewers that do not support Mermaid.

```mermaid
flowchart TD
    A[Camera 1 video] --> B1[Frame extraction]
    C[Camera 2 video] --> B2[Frame extraction]
    B1 --> D1[YOLO person detection]
    B2 --> D2[YOLO person detection]
    D1 --> E1[DeepSORT tracking]
    D2 --> E2[DeepSORT tracking]
    E1 --> F1[Person crops and local track IDs]
    E2 --> F2[Person crops and local track IDs]
    F1 --> G1[Re-ID, color, optional face features]
    F2 --> G2[Re-ID, color, optional face features]
    G1 --> H1[Camera 1 feature store]
    G2 --> H2[Camera 2 feature store]
    H1 --> I[Cross-camera feature comparison]
    H2 --> I
    I --> J[Weighted feature fusion]
    J --> K[Threshold and identity association]
    K --> L[Matched identities / application results]
    H1 --> M[Session JSON export]
    H2 --> M
    M --> N[Offline evaluation]
```

### 2.2 Processing stages

1.  **Video input:** The application receives one video for each camera.
2.  **Frame extraction:** Frames are read from both video streams.
3.  **Person detection:** A YOLO-based detector identifies person
    bounding boxes.
4.  **Tracking:** DeepSORT associates detections across frames and
    assigns local track IDs within each camera.
5.  **Feature extraction:** Person crops are used to obtain Re-ID
    embeddings, color descriptors, and optional face embeddings.
6.  **Feature-store update:** Features are stored separately for Camera
    1 and Camera 2.
7.  **Cross-camera matching:** The two feature stores are compared using
    the configured fusion logic.
8.  **Decision:** Candidate associations are evaluated against the
    matching threshold.
9.  **Export and evaluation:** Session data is exported to JSON for
    offline evaluation.

### 2.3 Feature-fusion concept

The configured weights imply the following conceptual combination:

``` text
D_fused = 0.70 × D_reid
        + 0.15 × D_color
        + 0.15 × D_face
```

This is the exact implemented formula only if the source code combines
normalized component distances in this way and handles missing face
features consistently. Verify the fusion function before describing this
equation as the implementation.

## 3. Technologies

  Component             Purpose
  --------------------- -----------------------------------------------
  Python                Main application and computer-vision pipeline
  Flask                 Web application and API routes
  OpenCV                Video reading and image processing
  YOLO / Ultralytics    Person detection
  DeepSORT              Multi-object tracking within each camera
  OSNet / Re-ID model   Person appearance feature extraction
  NumPy                 Feature-vector and distance calculations
  JSON / CSV            Session export and evaluation outputs

Confirm exact versions and dependencies using the repository's
dependency file. This list may not be exhaustive.

## 4. Repository Structure

Adjust this outline to match the actual checkout:

``` text
cam-surveillance-main/
├── app.py                 # Flask application and API routes
├── main.py                # Video-processing / tracking pipeline
├── evaluation.py          # Threshold-sweep and ablation evaluation
├── data/
│   └── ground_truth.json  # Manually verified cross-camera identity pairs
├── results/
│   ├── session_export_*.json
│   ├── threshold_sweep.csv
│   └── ablation_study.csv
├── templates/             # Web templates, if present
├── static/                # CSS, JavaScript, and static assets, if present
├── env/                   # Local virtual environment (do not commit)
└── README.md
```

## 5. Setup

### Requirements

-   Python version compatible with the project's installed
    computer-vision packages.
-   Camera video inputs for both cameras.
-   Required model checkpoints and weights.
-   CPU or a compatible GPU environment.

### Create and activate a virtual environment (Windows PowerShell)

``` powershell
python -m venv env
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\env\Scripts\Activate.ps1
```

### Install dependencies

If the repository contains `requirements.txt`:

``` powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install PyTorch/torchvision according to the local CPU/GPU configuration
and ensure model weights are available at the paths expected by the
code.

## 6. Run the Application

From the project root:

``` powershell
python app.py
```

The application has previously been accessed locally at:

``` text
http://127.0.0.1:5000
```

Open the application, provide the Camera 1 and Camera 2 videos, start
processing, and wait for processing to finish before exporting the
session.

> Flask's development server is intended for local development and
> testing, not production deployment.

## 7. Export a Session

The application exposes:

``` text
POST /api/export_session
```

PowerShell command:

``` powershell
Invoke-WebRequest -UseBasicParsing `
  -Uri "http://127.0.0.1:5000/api/export_session" `
  -Method POST
```

A successful response previously reported seven feature entries per
camera:

``` json
{
  "ok": true,
  "cam1_count": 7,
  "cam2_count": 7
}
```

Find the newest session export:

``` powershell
$session = Get-ChildItem ".\results\session_export_*.json" |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1

$session.FullName
```

Inspect it:

``` powershell
Get-Content $session.FullName -TotalCount 40
```

Check that `cam1_feature_store` and `cam2_feature_store` are populated.
A successful HTTP response alone does not prove that the features are
valid or that the two cameras contain the same people.

## 8. Ground Truth and Evaluation

### Ground-truth requirement

Evaluation requires verified correspondences between the local track IDs
from Camera 1 and Camera 2. Track IDs are camera-local; equal numeric
IDs do **not** automatically represent the same person.

Create `data/ground_truth.json` only after checking the videos and
confirming identity correspondences. Its exact JSON schema must match
`load_ground_truth()` in `evaluation.py`. Do not assume a schema without
inspecting that function.

Do not label uncertain identities as matches and do not create synthetic
ground truth.

### Run evaluation

After creating the ground-truth file in the exact required format:

``` powershell
$session = Get-ChildItem ".\results\session_export_*.json" |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1

python evaluation.py `
    --session $session.FullName `
    --ground_truth ".\data\ground_truth.json"
```

Check available options with:

``` powershell
python evaluation.py --help
```

### Expected evaluation artifacts

The evaluation workflow is intended to produce:

``` text
results/
├── session_export_<timestamp>.json
├── threshold_sweep.csv
└── ablation_study.csv
```

Inspect the current `evaluation.py` for the exact CSV columns and
configurations.

### Metrics

-   **Precision:** proportion of predicted matches that are correct.
-   **Recall:** proportion of ground-truth matches that are recovered.
-   **F1-score:** harmonic mean of precision and recall.
-   **Rank-1 accuracy:** proportion of queries for which the top-ranked
    gallery candidate is the correct identity.

Do not report performance values until evaluation completes successfully
using independently verified ground truth. Seven feature entries per
camera are processing counts, not accuracy measurements.

## 9. Troubleshooting

  -----------------------------------------------------------------------
  Problem                             Checks
  ----------------------------------- -----------------------------------
  `Missing/invalid 'cam' field`       Ensure the upload request
                                      identifies the camera as `cam1` or
                                      `cam2`, as required by the
                                      endpoint.

  Empty feature stores                Confirm both pipelines ran, videos
                                      opened, frames were processed,
                                      detections and confirmed tracks
                                      were produced, and features were
                                      registered before export.

  Export reports zero entries         Check processing logs and confirm
                                      export occurs after processing
                                      finishes.

  Session file not found              Confirm the working directory is
                                      the project root and inspect
                                      `results/`.

  `ground_truth.json` not found       Create it using verified
                                      cross-camera labels and the schema
                                      expected by `evaluation.py`.

  JSON/schema error during evaluation Inspect `load_ground_truth()` and
                                      validate the file structure and ID
                                      types.

  Missing package/model error         Install the required dependencies
                                      and verify model-weight paths.
  -----------------------------------------------------------------------

## 10. Experimental Validity and Limitations

-   Camera-local track IDs are not global person identities.
-   A valid cross-camera test requires distinct camera views or
    independently captured streams with people that can be verified
    across views.
-   Reusing the same video as both camera inputs does not establish
    general cross-camera performance.
-   A seven-identity test is useful for debugging but is not sufficient
    by itself to support broad performance claims.
-   Face features may be unavailable due to visibility, image quality,
    or pose. The fusion implementation must define how missing face
    features are handled.
-   Report the number of identities, verified cross-camera pairs, test
    videos, threshold-selection method, and evaluation protocol
    alongside metrics.
-   Never replace missing measurements with estimated or fabricated
    Precision, Recall, F1, or Rank-1 values.

## 11. Reproducibility Checklist

-   [ ] Camera 1 and Camera 2 inputs are documented.
-   [ ] Both videos are processed successfully.
-   [ ] Both exported feature stores are non-empty.
-   [ ] Track IDs are mapped to real people using video verification.
-   [ ] The ground-truth file matches the evaluator's required schema.
-   [ ] The evaluation script completes without errors.
-   [ ] Threshold-sweep and ablation CSV files are generated.
-   [ ] Reported metrics are copied from the generated evaluation
    outputs.
-   [ ] Dataset size and experimental limitations are disclosed.

## 12. References

Add citations for the exact detector, tracker, Re-ID architecture,
datasets, and pretrained weights used by this implementation. Include
relevant papers and licenses. Do not cite a model or dataset unless the
source code confirms it is used.

------------------------------------------------------------------------

**Maintainer note:** Keep this README synchronized with the
implementation. Verify exact model names, package versions, fusion
formula, ground-truth JSON schema, API routes, and CSV columns against
the current source before treating this document as a definitive
technical specification.
