# LiftLens — Computer Vision Exercise Tracker

LiftLens is a webcam-based strength-training application that combines real-time computer vision, automated weight recognition, workout management, and exercise form assessment. It helps users perform structured dumbbell workouts while monitoring repetitions, sets, rest intervals, and movement quality.

Developed by a three-member software engineering team at Wright State University during Fall 2026, the project brings together computer vision, application development, user interface design, requirements engineering, and software testing.

**Project website:** [LiftLens](https://ayines.github.io/LiftLens-Website/) · [Weekly development reports](https://ayines.github.io/LiftLens-Website/reports.html)

## Project Overview

Traditional workout tracking often relies on manually recording weights, repetitions, and sets. LiftLens uses a standard webcam and visual markers on dumbbells to automate parts of this process. The system combines body landmark detection and joint-angle analysis with workout configuration, live feedback, and historical workout records.

The application is designed to support structured upper-body strength training without requiring wearable sensors or specialized motion-capture hardware.

## Key Features

| Feature | Description |
| --- | --- |
| User accounts | Registration, authentication, credential validation, and role-based access. |
| Account administration | Administrator interface for viewing user accounts and managing locked accounts. |
| Workout configuration | Exercise selection, target repetitions, number of sets, rest duration, and input validation. |
| Automatic weight recognition | Webcam-based AprilTag detection identifies the dumbbell weight before a workout. |
| Pose estimation | Real-time tracking of body landmarks through MediaPipe. |
| Exercise tracking | Joint-angle analysis, repetition counting, set tracking, and form feedback. |
| Rest management | Countdown timer and previous-set performance information between sets. |
| Workout assessment | End-of-workout assessment allows users to report perceived difficulty. |
| Workout history | Designed to provide access to previous routines, weights, repetitions, sets, rest intervals, and form scores. |

## Supported Exercises

| Exercise | Tracking approach |
| --- | --- |
| Dumbbell bicep curl | Elbow-angle analysis to monitor flexion and extension and identify completed repetitions. |
| Dumbbell lateral raise | Shoulder-angle analysis to monitor arm elevation and lowering. |

Exercise-specific movement thresholds are used to assess performance and distinguish correct, intermediate, and incorrect form. The live camera overlay provides visual feedback as the user exercises.

## Application Workflow

1. Create an account or sign in to the application.
2. Select a supported exercise and review its correct form.
3. Present an AprilTag-equipped dumbbell to the webcam for automatic weight identification.
4. Configure repetitions, sets, and rest duration.
5. Begin the workout with live pose tracking, repetition counting, and form feedback.
6. Follow the rest countdown between sets and review the previous set's performance.
7. Complete the workout and provide a difficulty assessment.
8. Review recorded workout information through the history feature.

## System Architecture

The following diagram illustrates the logical application workflow and major components, rather than the exact source-code structure.

```mermaid
flowchart TD
    A[Application interface] --> B[Authentication]
    B --> C[Regular user]
    B --> D[Administrator]
    D --> E[Account management]
    C --> F[Workout setup]
    C --> H[Workout history]
    W[Webcam] --> T[AprilTag detection]
    T --> F
    F --> P[Workout tracking]
    W --> M[MediaPipe pose estimation]
    M --> J[Joint-angle analysis]
    J --> P
    P --> R[Repetition and form assessment]
    R --> S[Set and rest management]
    S -->|Next set| P
    S -->|Workout complete| O[Workout assessment]
    O --> K[Workout records]
    K --> H
```

### Computer Vision and Pose Tracking

OpenCV handles camera input and visual overlays. MediaPipe estimates body landmarks from video frames. The tracking logic calculates relevant joint angles from landmark coordinates and uses exercise-specific thresholds and movement states to detect repetitions and assess form. This separates raw landmark detection from exercise-specific tracking logic.

### AprilTag Weight Recognition

Each supported dumbbell is associated with a unique AprilTag ID mapped to a weight value. The camera scans the tag during workout setup, and the recognized weight is associated with the session. Four tag-to-weight mappings were developed and tested. The intended workflow confirms the weight before exercise tracking begins, avoiding continuous weight scanning during repetitions.

### User and Administrator Accounts

The application uses a shared sign-in interface and directs users to the appropriate interface based on their account role. Regular user accounts are locked after three failed login attempts. Administrators can manage locked user accounts and are exempt from automatic lockout, allowing them to restore access. The project requirements also specify password validation and password generation during account recovery.

### Workout Management and History

The workout workflow maintains exercise settings, current repetition and set information, form assessment, and rest timing. An end-of-workout assessment captures the user's perceived workout difficulty. The workout history is designed to let users review past routines and compare recorded workout details over time.

## Technology Stack

| Technology | Purpose |
| --- | --- |
| Python | Application logic and computer vision processing |
| OpenCV | Webcam capture, image processing, and visual overlays |
| MediaPipe | Human pose estimation and body landmark detection |
| AprilTag | Fiducial marker detection for weight recognition |
| Git and GitHub | Version control and collaborative development |
| GitHub Pages | Public project documentation and weekly reports |


## Getting Started

### Prerequisites

- Python 3.10 or later
- A functional webcam
- Dumbbells with corresponding AprilTag markers
- Required Python dependencies

### Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/AyineS/LiftLens.git
   cd LiftLens
   ```

2. Create a virtual environment:

   ```bash
   python -m venv .venv
   ```

3. Activate the virtual environment:

   **Windows:**

   ```bash
   .venv\Scripts\activate
   ```

   **Linux/macOS:**

   ```bash
   source .venv/bin/activate
   ```

4. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

### Running the Application

Launch LiftLens from the root directory of the repository:

```bash
python LiftLens.py
```

Ensure that the webcam is connected and accessible before
starting a workout.

The application uses `LiftLens.py` as its main entry point.
All supporting files and directories must remain in their
original locations for proper functionality.

## Testing and Validation

The team used requirements-based test cases, recorded expected and actual outcomes, tested individual computer vision components, and performed integration testing and debugging in preparation for the final demonstration.

Test areas include account registration and lockout, administrator recovery, exercise setup, AprilTag recognition, pose tracking, repetition counting, form feedback, rest countdown, workout assessment, and workout history. Detailed test results and reproducible test instructions can be added with the final source code.

## Limitations

- Pose estimation depends on camera placement, lighting, landmark visibility, and the user's position.
- Automatic weight recognition requires a visible, correctly configured AprilTag.
- Exercise assessment is based on the supported movement rules and is not a substitute for professional fitness or medical advice.
- LiftLens is an academic software engineering project; it is not presented as a production-hardened authentication or fitness system.

## Development Team

| Team Member | Project Role |
| --- | --- |
| Seniya Senanayake | Feature & Integration Developer |
| Jack Thompson | App Developer |
| Joe Asbill | UI/UX Designer |

The project was developed collaboratively, with shared responsibilities across implementation, integration, testing, and documentation. See the [team page](https://ayines.github.io/LiftLens-Website/team.html) and [development reports](https://ayines.github.io/LiftLens-Website/reports.html) for additional project history.

## Project Documentation

- [Official project website](https://ayines.github.io/LiftLens-Website/)
- [Project requirements](https://ayines.github.io/LiftLens-Website/requirements.html)
- [Weekly development reports](https://ayines.github.io/LiftLens-Website/reports.html)
- [Project website source](https://github.com/AyineS/LiftLens-Website)

## Project Status

Developed and demonstrated as a Fall 2026 academic team project. This repository is intended to host the complete application source code and supporting documentation. Source publication and licensing are subject to the team's and university's applicable permissions.
