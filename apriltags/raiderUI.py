import tkinter as tk
from tkinter import messagebox, ttk
from datetime import datetime
import os

import cv2
from PIL import Image, ImageTk
from apriltags.tag_detector import detect_weight, draw_tags
from pose_tracker_backend import PoseTrackerEngine


# -------------------- SETTINGS --------------------

GREEN = "#046A38"
GOLD = "#CBA052"
WHITE = "#FFFFFF"
LIGHT_GRAY = "#F2F2F2"
DARK_GRAY = "#555555"

ACCOUNT_FILE = "accounts.txt"
HISTORY_FILE = "workout_history.txt"

root = tk.Tk()
root.title("RaiderTrainer")
root.geometry("700x600")
root.configure(bg=LIGHT_GRAY)

current_user = None
current_role = None


# -------------------- ACCOUNT FILE --------------------

def read_accounts():
    accounts = []

    if os.path.exists(ACCOUNT_FILE):
        with open(ACCOUNT_FILE, "r") as file:
            for line in file:
                parts = line.strip().split("|")

                if len(parts) == 5:
                    accounts.append({
                        "username": parts[0],
                        "password": parts[1],
                        "role": parts[2],
                        "attempts": int(parts[3]),
                        "locked": parts[4] == "1"
                    })

    return accounts


def save_accounts(accounts):
    with open(ACCOUNT_FILE, "w") as file:
        for account in accounts:
            file.write(
                account["username"] + "|" +
                account["password"] + "|" +
                account["role"] + "|" +
                str(account["attempts"]) + "|" +
                str(int(account["locked"])) + "\n"
            )


def create_default_admin():
    accounts = read_accounts()

    if not any(a["role"] == "admin" for a in accounts):
        accounts.append({
            "username": "admin001",
            "password": "Admin!12345A",
            "role": "admin",
            "attempts": 0,
            "locked": False
        })
        save_accounts(accounts)


# -------------------- UI HELPERS --------------------

def clear_screen():
    for widget in root.winfo_children():
        widget.destroy()


def make_header(title):
    header = tk.Frame(root, bg=GREEN, height=110)
    header.pack(fill="x")

    tk.Label(
        header,
        text=title,
        font=("Arial", 28, "bold"),
        bg=GREEN,
        fg=GOLD
    ).pack(pady=30)


def make_button(parent, text, command):
    return tk.Button(
        parent,
        text=text,
        command=command,
        font=("Arial", 12),
        bg=GREEN,
        fg=WHITE,
        activebackground=GOLD,
        width=22,
        pady=5
    )


def make_entry(parent, show=None):
    return tk.Entry(parent, width=28, font=("Arial", 12), show=show)


# -------------------- ACCOUNT VALIDATION --------------------

def valid_username(username):
    if len(username) != 8:
        return False

    for character in username:
        if character < "a" or character > "z":
            return False

    return True


def valid_password(password):
    if len(password) != 12:
        return False

    has_upper = False
    has_lower = False
    has_number = False
    has_symbol = False

    for character in password:
        if character.isupper():
            has_upper = True
        elif character.islower():
            has_lower = True
        elif character.isdigit():
            has_number = True
        else:
            has_symbol = True

    return has_upper and has_lower and has_number and has_symbol


# -------------------- HOME SCREEN --------------------

def show_home():
    clear_screen()
    make_header("RaiderTrainer")

    tk.Label(
        root,
        text="Welcome to RaiderTrainer!",
        font=("Arial", 18),
        bg=LIGHT_GRAY
    ).pack(pady=35)

    make_button(root, "Login", show_login).pack(pady=10)
    make_button(root, "Create Account", show_create_account).pack(pady=10)


# -------------------- CREATE ACCOUNT --------------------

def show_create_account():
    clear_screen()
    make_header("Create Account")

    tk.Label(root, text="Username (8 lowercase letters):",
             bg=LIGHT_GRAY).pack(pady=(25, 5))
    username_entry = make_entry(root)
    username_entry.pack()

    tk.Label(root, text="Password (12 characters):",
             bg=LIGHT_GRAY).pack(pady=(15, 5))
    password_entry = make_entry(root, show="*")
    password_entry.pack()

    tk.Label(
        root,
        text="Password needs uppercase, lowercase, number, and symbol.",
        bg=LIGHT_GRAY,
        fg=DARK_GRAY
    ).pack(pady=8)

    def create_account():
        username = username_entry.get()
        password = password_entry.get()

        if not valid_username(username):
            messagebox.showerror(
                "Invalid Username",
                "Username must be exactly 8 lowercase letters."
            )
            return

        if not valid_password(password):
            messagebox.showerror(
                "Invalid Password",
                "Password must be 12 characters and include an "
                "uppercase letter, lowercase letter, number, and symbol."
            )
            return

        accounts = read_accounts()

        for account in accounts:
            if account["username"] == username:
                messagebox.showerror(
                    "Account Exists",
                    "That username is already taken."
                )
                return

        accounts.append({
            "username": username,
            "password": password,
            "role": "user",
            "attempts": 0,
            "locked": False
        })

        save_accounts(accounts)

        messagebox.showinfo("Success", "Account created successfully.")
        show_login()

    make_button(root, "Create Account", create_account).pack(pady=15)
    make_button(root, "Back", show_home).pack(pady=5)


# -------------------- LOGIN --------------------

def show_login():
    clear_screen()
    make_header("Login")

    tk.Label(root, text="Username:", bg=LIGHT_GRAY).pack(pady=(30, 5))
    username_entry = make_entry(root)
    username_entry.pack()

    tk.Label(root, text="Password:", bg=LIGHT_GRAY).pack(pady=(15, 5))
    password_entry = make_entry(root, show="*")
    password_entry.pack()

    def login():
        global current_user, current_role

        username = username_entry.get()
        password = password_entry.get()
        accounts = read_accounts()

        for account in accounts:
            if account["username"] == username:

                if account["locked"]:
                    messagebox.showerror(
                        "Account Locked",
                        "Contact an administrator to unlock this account."
                    )
                    return

                if account["password"] == password:
                    account["attempts"] = 0
                    save_accounts(accounts)

                    current_user = username
                    current_role = account["role"]

                    if current_role == "admin":
                        show_admin()
                    else:
                        show_user()

                    return

                if account["role"] == "user":
                    account["attempts"] += 1

                    if account["attempts"] >= 3:
                        account["locked"] = True
                        messagebox.showerror(
                            "Account Locked",
                            "Three failed attempts. Contact an administrator."
                        )
                    else:
                        messagebox.showerror(
                            "Login Failed",
                            "Incorrect password. Attempts: " +
                            str(account["attempts"])
                        )

                    save_accounts(accounts)
                    return

                messagebox.showerror("Login Failed", "Incorrect password.")
                return

        messagebox.showerror("Login Failed", "Account not found.")

    make_button(root, "Login", login).pack(pady=20)
    make_button(root, "Back", show_home).pack(pady=5)


# -------------------- USER HOME --------------------

def show_user():
    clear_screen()
    make_header("RaiderTrainer")

    tk.Label(
        root,
        text="Welcome, " + current_user,
        font=("Arial", 16),
        bg=LIGHT_GRAY
    ).pack(pady=25)

    make_button(root, "Start Workout", start_workout).pack(pady=10)
    make_button(root, "Workout History", view_history).pack(pady=10)
    make_button(root, "Logout", logout).pack(pady=10)


# -------------------- APRILTAG WEIGHT DETECTION --------------------

def select_weight():
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        camera.release()
        messagebox.showerror(
            "Camera Error",
            "Could not open the camera. Check the camera number."
        )
        return None

    detected_weight = None

    try:
        while True:
            success, frame = camera.read()

            if not success:
                messagebox.showerror(
                    "Camera Error",
                    "Could not read from the camera."
                )
                break

            result = detect_weight(frame)

            draw_tags(frame)

            cv2.putText(
                frame,
                "Show weight AprilTag - Press Q to cancel",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.imshow("Select Weight", frame)

            if result and result.get("weight") is not None:
                detected_weight = result["weight"]

                cv2.waitKey(500)
                break

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()

    return detected_weight


# -------------------- WORKOUT SETUP --------------------

def start_workout():
    window = tk.Toplevel(root)
    window.title("Start Workout")
    window.geometry("1000x650")
    window.minsize(800, 600)
    window.configure(bg=LIGHT_GRAY)

    tk.Label(
        window, text="Workout Setup", font=("Arial", 22, "bold"),
        bg=GREEN, fg=GOLD, pady=12
    ).pack(fill="x")

    form = tk.Frame(window, bg=LIGHT_GRAY)
    form.pack(pady=10)

    tk.Label(form, text="Exercise:", bg=LIGHT_GRAY).grid(row=0, column=0, padx=8, pady=6, sticky="e")
    exercise_box = ttk.Combobox(
        form, values=["Bicep Curl", "Lateral Raise"],
        state="readonly", width=22
    )
    exercise_box.current(0)
    exercise_box.grid(row=0, column=1, pady=6)

    tk.Label(form, text="Number of Sets:", bg=LIGHT_GRAY).grid(row=1, column=0, padx=8, pady=6, sticky="e")
    sets_entry = make_entry(form)
    sets_entry.insert(0, "3")
    sets_entry.grid(row=1, column=1, pady=6)

    tk.Label(form, text="Reps per Set:", bg=LIGHT_GRAY).grid(row=2, column=0, padx=8, pady=6, sticky="e")
    reps_entry = make_entry(form)
    reps_entry.insert(0, "10")
    reps_entry.grid(row=2, column=1, pady=6)

    tk.Label(form, text="Rest Between Sets (seconds):", bg=LIGHT_GRAY).grid(row=3, column=0, padx=8, pady=6, sticky="e")
    rest_entry = make_entry(form)
    rest_entry.insert(0, "60")
    rest_entry.grid(row=3, column=1, pady=6)

    detected_weight = {"value": None}
    weight_label = tk.Label(window, text="Weight: Not detected", bg=LIGHT_GRAY, font=("Arial", 12))
    weight_label.pack(pady=4)

    def detect_and_fill_weight():
        weight = select_weight()
        if weight is not None:
            detected_weight["value"] = weight
            weight_label.config(text="Detected Weight: " + str(weight))
        else:
            weight_label.config(text="Weight: Not detected")

    video_label = tk.Label(window, bg="black")
    video_label.pack(pady=4)

    progress_label = tk.Label(
        window,
        text="Choose settings and scan the weight to begin.",
        bg=LIGHT_GRAY,
        font=("Arial", 20, "bold"),
        justify="center"
    )
    progress_label.pack(pady=6)
    feedback_label = tk.Label(window, text="Feedback: Waiting to start", bg=LIGHT_GRAY, font=("Arial", 12), wraplength=850)
    feedback_label.pack(pady=3)
    score_label = tk.Label(window, text="Correctness Score: 0%", bg=LIGHT_GRAY, font=("Arial", 12, "bold"))
    score_label.pack(pady=3)
    rest_label = tk.Label(
        window,
        text="",
        bg=LIGHT_GRAY,
        fg=GREEN,
        font=("Arial", 18, "bold"),
        width=30,
        pady=10
    )
    rest_label.pack(pady=8)

    workout = {"camera": None, "engine": None, "after_id": None, "running": False, "saved": False, "photo": None}

    def cleanup():
        workout["running"] = False
        if workout["after_id"] is not None:
            try:
                window.after_cancel(workout["after_id"])
            except tk.TclError:
                pass
            workout["after_id"] = None
        if workout["camera"] is not None:
            workout["camera"].release()
            workout["camera"] = None
        if workout["engine"] is not None:
            try:
                workout["engine"].close()
            except Exception:
                pass
            workout["engine"] = None

    def close_window():
        cleanup()
        window.destroy()

    def save_completed_workout(result):
        if workout["saved"]:
            return
        workout["saved"] = True
        with open(HISTORY_FILE, "a") as file:
            file.write(
                current_user + "|" +
                datetime.now().strftime("%Y-%m-%d %H:%M") + "|" +
                exercise_box.get() + "|" +
                str(detected_weight["value"]) + "|" +
                str(result["sets"]) + "|" +
                str(result["reps_per_set"]) + "|" +
                str(int(rest_entry.get())) + "|" +
                str(result["correctness_score"]) + "|" +
                str(result["correct_reps"]) + "|" +
                str(result["invalid_attempts"]) + "\n"
            )

    def update_frame():
        if not workout["running"]:
            return

        success, frame = workout["camera"].read()
        if not success:
            messagebox.showerror("Camera Error", "Could not read from the workout camera.", parent=window)
            cleanup()
            return

        try:
            annotated_frame, status = workout["engine"].process_frame(frame)
        except Exception as error:
            messagebox.showerror("Pose Tracking Error", "Pose tracking stopped.\n\n" + str(error), parent=window)
            cleanup()
            return

        rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        image.thumbnail((640, 360))
        workout["photo"] = ImageTk.PhotoImage(image=image)
        video_label.config(image=workout["photo"])

        progress_label.config(
            text="SET " + str(status["current_set"]) + " OF " + str(status["total_sets"]) +
            "\nREPS: " + str(status["valid_reps"]) + "/" + str(status["target_reps"]) +
            "\nInvalid attempts: " + str(status["invalid_attempts"]),
            font=("Arial", 20, "bold"),
            justify="center"
        )
        feedback_label.config(text="Feedback: " + str(status["feedback"]))
        score_label.config(text="Correctness Score: " + str(status["correctness_score"]) + "%")

        if status["resting"]:
            rest_label.config(
                text="RESTING - " + str(status["rest_remaining"]) + " seconds left",
                bg=GOLD,
                fg=GREEN
            )
        else:
            rest_label.config(text="", bg=LIGHT_GRAY)

        if status["finished"]:
            workout["running"] = False
            result = workout["engine"].get_workout_result()
            save_completed_workout(result)
            cleanup()
            messagebox.showinfo(
                "Workout Complete",
                "Workout saved to history.\n\nCorrect reps: " + str(result["correct_reps"]) +
                "\nInvalid attempts: " + str(result["invalid_attempts"]) +
                "\nCorrectness score: " + str(result["correctness_score"]) + "%",
                parent=window
            )
            close_window()
            return

        workout["after_id"] = window.after(15, update_frame)

    def begin_workout():
        if detected_weight["value"] is None:
            messagebox.showerror("Weight Required", "Scan an AprilTag to identify the weight before starting.", parent=window)
            return

        try:
            sets = int(sets_entry.get())
            reps = int(reps_entry.get())
            rest = int(rest_entry.get())
        except ValueError:
            messagebox.showerror("Invalid Input", "Sets, reps, and rest must be whole numbers.", parent=window)
            return

        if sets < 1 or reps < 1 or rest < 0:
            messagebox.showerror("Invalid Input", "Sets and reps must be positive. Rest cannot be negative.", parent=window)
            return

        exercise_map = {"Bicep Curl": "curl", "Lateral Raise": "lateral_raise"}
        try:
            workout["engine"] = PoseTrackerEngine(
                exercise=exercise_map[exercise_box.get()],
                target_reps=reps,
                total_sets=sets,
                rest_seconds=rest
            )
        except Exception as error:
            messagebox.showerror(
                "Pose Tracker Error",
                "Could not start pose tracking. Check that MediaPipe is installed and that the pose model can be downloaded.\n\n" + str(error),
                parent=window
            )
            cleanup()
            return

        # Use the webcam, which is camera 0.
        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not camera.isOpened():
            camera.release()
            messagebox.showerror("Camera Error", "Could not open camera 0.", parent=window)
            cleanup()
            return

        workout["camera"] = camera
        workout["running"] = True
        for control in (exercise_box, sets_entry, reps_entry, rest_entry):
            control.config(state="disabled")
        start_button.config(state="disabled")
        scan_button.config(state="disabled")
        progress_label.config(text="Workout started. Keep your upper body visible in the camera.")
        update_frame()

    scan_button = make_button(window, "Scan AprilTag for Weight", detect_and_fill_weight)
    scan_button.pack(pady=4)

    start_button = make_button(window, "Begin Workout", begin_workout)
    start_button.pack(pady=6)
    make_button(window, "Cancel Workout", close_window).pack(pady=5)
    window.protocol("WM_DELETE_WINDOW", close_window)


# -------------------- WORKOUT HISTORY --------------------

def view_history():
    clear_screen()
    make_header("Workout History")

    columns = ("date", "exercise", "weight", "sets", "reps", "rest", "score", "correct", "invalid")
    table = ttk.Treeview(root, columns=columns, show="headings", height=12)

    headings = {
        "date": "Date", "exercise": "Exercise", "weight": "Weight",
        "sets": "Sets", "reps": "Reps/Set", "rest": "Rest (sec)",
        "score": "Score (%)", "correct": "Correct Reps", "invalid": "Invalid"
    }
    widths = {"date": 130, "exercise": 100, "weight": 65, "sets": 45,
              "reps": 65, "rest": 65, "score": 75, "correct": 85, "invalid": 65}
    for column in columns:
        table.heading(column, text=headings[column])
        table.column(column, width=widths[column], anchor="center")

    table.pack(fill="both", expand=True, padx=8, pady=15)

    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r") as file:
            for line in file:
                parts = line.strip().split("|")
                if len(parts) >= 7 and parts[0] == current_user:
                    # Older records contain only the first seven fields.
                    extra = parts[7:10] if len(parts) >= 10 else ["N/A", "N/A", "N/A"]
                    table.insert("", "end", values=(
                        parts[1], parts[2], parts[3], parts[4], parts[5], parts[6],
                        extra[0], extra[1], extra[2]
                    ))

    make_button(root, "Back", show_user).pack(pady=10)


# -------------------- ADMIN SCREEN --------------------

def show_admin():
    clear_screen()
    make_header("Administrator")

    tk.Label(
        root,
        text="Account Management",
        font=("Arial", 16),
        bg=LIGHT_GRAY
    ).pack(pady=15)

    accounts = read_accounts()
    table = ttk.Treeview(
        root,
        columns=("username", "role", "locked"),
        show="headings",
        height=12
    )

    table.heading("username", text="Username")
    table.heading("role", text="Role")
    table.heading("locked", text="Locked")

    table.pack(fill="both", expand=True, padx=15, pady=10)

    for account in accounts:
        table.insert(
            "",
            "end",
            values=(
                account["username"],
                account["role"],
                "Yes" if account["locked"] else "No"
            )
        )

    def unlock_account():
        selected = table.selection()

        if not selected:
            messagebox.showerror(
                "Select Account",
                "Select an account first."
            )
            return

        username = table.item(selected[0], "values")[0]
        accounts = read_accounts()

        for account in accounts:
            if account["username"] == username:
                account["locked"] = False
                account["attempts"] = 0

        save_accounts(accounts)
        show_admin()

    make_button(root, "Unlock Selected Account", unlock_account).pack(pady=5)
    make_button(root, "Refresh Accounts", show_admin).pack(pady=5)
    make_button(root, "Logout", logout).pack(pady=5)


# -------------------- LOGOUT --------------------

def logout():
    global current_user, current_role

    current_user = None
    current_role = None
    show_home()


# -------------------- START PROGRAM --------------------

create_default_admin()
show_home()
root.mainloop()