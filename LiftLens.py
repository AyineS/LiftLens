import tkinter as tk
from tkinter import messagebox, ttk
from datetime import datetime
import os
import random
import string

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
root.title("LiftLens")
root.geometry("700x600")
root.configure(bg=LIGHT_GRAY)

current_user = None
current_role = None
workout_settings = {}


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
    admin_exists = False

    for account in accounts:
        if account["role"] == "admin":
            admin_exists = True
            # Update the earlier default admin name so it follows the
            # same eight-lowercase-letter rule as regular accounts.
            if not valid_username(account["username"]):
                account["username"] = "adminone"
            if not valid_password(account["password"]):
                account["password"] = generate_password()
            break

    if not admin_exists:
        accounts.append({
            "username": "adminone",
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


def generate_password():
    # Exactly 12 characters with uppercase, lowercase, number, and symbol.
    characters = [
        random.choice(string.ascii_uppercase),
        random.choice(string.ascii_lowercase),
        random.choice(string.digits),
        random.choice("!@#$%^&*()-_=+")
    ]
    all_characters = string.ascii_letters + string.digits + "!@#$%^&*()-_=+"
    while len(characters) < 12:
        characters.append(random.choice(all_characters))
    random.shuffle(characters)
    return "".join(characters)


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
    make_header("LiftLens")

    tk.Label(
        root,
        text="Welcome to LiftLens!",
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

                # Administrators are not locked out after failed attempts.
                if account["role"] == "admin":
                    messagebox.showerror(
                        "Login Failed",
                        "Incorrect administrator password."
                    )
                    return

                # Regular users are locked after three failed attempts.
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
                        str(account["attempts"]) + "/3"
                    )

                save_accounts(accounts)
                return

        messagebox.showerror("Login Failed", "Account not found.")

    make_button(root, "Login", login).pack(pady=20)
    make_button(root, "Back", show_home).pack(pady=5)


# -------------------- USER HOME --------------------

def show_user():
    clear_screen()
    make_header("LiftLens")

    tk.Label(
        root,
        text="Welcome, " + current_user,
        font=("Arial", 16),
        bg=LIGHT_GRAY
    ).pack(pady=25)

    make_button(root, "Start Workout", start_workout).pack(pady=10)
    make_button(root, "Workout History", view_history).pack(pady=10)
    make_button(root, "Change Password", change_password).pack(pady=10)
    make_button(root, "Logout", logout).pack(pady=10)



    
# -------------------- CHANGE PASSWORD --------------------

def change_password():
    window = tk.Toplevel(root)
    window.title("Change Password")
    window.geometry("400x350")
    window.configure(bg=LIGHT_GRAY)

    tk.Label(
        window,
        text="Change Password",
        font=("Arial", 18, "bold"),
        bg=GREEN,
        fg=GOLD,
        pady=12
    ).pack(fill="x")

    tk.Label(window, text="Current Password:", bg=LIGHT_GRAY).pack(pady=(15, 5))
    current_entry = make_entry(window, show="*")
    current_entry.pack()

    tk.Label(window, text="New Password:", bg=LIGHT_GRAY).pack(pady=(10, 5))
    new_entry = make_entry(window, show="*")
    new_entry.pack()

    tk.Label(window, text="Confirm New Password:", bg=LIGHT_GRAY).pack(pady=(10, 5))
    confirm_entry = make_entry(window, show="*")
    confirm_entry.pack()

    def save_password():
        current_password = current_entry.get()
        new_password = new_entry.get()
        confirm_password = confirm_entry.get()

        accounts = read_accounts()

        for account in accounts:
            if account["username"] == current_user:

                if account["password"] != current_password:
                    messagebox.showerror(
                        "Error",
                        "Your current password is incorrect.",
                        parent=window
                    )
                    return

                if not valid_password(new_password):
                    messagebox.showerror(
                        "Invalid Password",
                        "Password must be exactly 12 characters and include "
                        "an uppercase letter, lowercase letter, number, "
                        "and special character.",
                        parent=window
                    )
                    return

                if new_password != confirm_password:
                    messagebox.showerror(
                        "Error",
                        "The new passwords do not match.",
                        parent=window
                    )
                    return

                if new_password == current_password:
                    messagebox.showerror(
                        "Error",
                        "Choose a different password.",
                        parent=window
                    )
                    return

                account["password"] = new_password
                save_accounts(accounts)

                messagebox.showinfo(
                    "Success",
                    "Your password has been changed.",
                    parent=window
                )
                window.destroy()
                return

        messagebox.showerror(
            "Error",
            "Account not found.",
            parent=window
        )

    make_button(window, "Save New Password", save_password).pack(pady=15)
    make_button(window, "Cancel", window.destroy).pack(pady=5)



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



# -------------------- EXERCISE DEMONSTRATION VIDEO --------------------


def play_exercise_video(exercise):
    video_file = ""

    if exercise == "Bicep Curl":
        video_file = "dumbbell-bicep-curl.mp4"
    elif exercise == "Lateral Raise":
        video_file = "LateralRaise.mp4"
    else:
        return

    # Ask whether the user wants to watch the video
    choice = messagebox.askyesno(
        "Exercise Demonstration",
        "Would you like to watch the " + exercise + " demonstration?\n\n"
        "Select Yes to watch or No to skip."
    )

    if not choice:
        return

    video_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        video_file
    )

    if not os.path.exists(video_path):
        messagebox.showerror(
            "Video Not Found",
            "Could not find " + video_file
        )
        return

    video = cv2.VideoCapture(video_path)

    if not video.isOpened():
        messagebox.showerror(
            "Video Error",
            "Could not play the exercise video."
        )
        return

    fps = video.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30

    window_name = "Exercise Demonstration"

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(
        window_name,
        cv2.WND_PROP_FULLSCREEN,
        cv2.WINDOW_FULLSCREEN
    )

    try:
        while True:
            success, frame = video.read()

            if not success:
                break

            cv2.putText(
                frame,
                "Press Q to skip the rest of the video",
                (40, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            cv2.imshow(window_name, frame)

            key = cv2.waitKey(max(1, int(1000 / fps))) & 0xFF

            if key == ord("q"):
                break

    finally:
        video.release()
        cv2.destroyAllWindows()



# -------------------- WORKOUT SETUP --------------------

def start_workout():
    # Hide the homepage so it cannot overlap the workout window.
    root.withdraw()

    window = tk.Toplevel(root)
    window.title("Start Workout")
    window.geometry("1000x760")
    window.attributes("-fullscreen", True)
    window.configure(bg=LIGHT_GRAY)
    window.lift()
    window.focus_force()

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
    saved_settings = workout_settings.get(current_user, {"sets": 3, "reps": 10, "rest": 15})
    sets_entry.insert(0, str(saved_settings["sets"]))
    sets_entry.grid(row=1, column=1, pady=6)

    tk.Label(form, text="Reps per Set:", bg=LIGHT_GRAY).grid(row=2, column=0, padx=8, pady=6, sticky="e")
    reps_entry = make_entry(form)
    reps_entry.insert(0, str(saved_settings["reps"]))
    reps_entry.grid(row=2, column=1, pady=6)

    tk.Label(form, text="Rest Between Sets (seconds):", bg=LIGHT_GRAY).grid(row=3, column=0, padx=8, pady=6, sticky="e")
    rest_entry = make_entry(form)
    rest_entry.insert(0, str(saved_settings["rest"]))
    rest_entry.grid(row=3, column=1, pady=6)

    detected_weight = {"value": None}
    weight_label = tk.Label(window, text="Weight: Not detected", bg=LIGHT_GRAY, font=("Arial", 12))
    weight_label.pack(pady=4)

    def detect_and_fill_weight():
        weight = select_weight()
        if weight is not None:
            detected_weight["value"] = weight
            weight_label.config(text="Detected Weight: " + str(weight) + " lbs")
        else:
            weight_label.config(text="Weight: Not detected")

    video_label = tk.Label(window, bg="black")
    video_label.pack(pady=4)

    progress_label = tk.Label(window, text="Choose settings and scan the weight to begin.", bg=LIGHT_GRAY, font=("Arial", 12))
    progress_label.pack(pady=3)
    feedback_label = tk.Label(window, text="Feedback: Waiting to start", bg=LIGHT_GRAY, font=("Arial", 12), wraplength=850)
    feedback_label.pack(pady=3)
    score_label = tk.Label(window, text="Correctness Score: 0%", bg=LIGHT_GRAY, font=("Arial", 12, "bold"))
    score_label.pack(pady=3)
    rest_label = tk.Label(window, text="", bg=LIGHT_GRAY, fg=GREEN, font=("Arial", 18, "bold"), width=30)
    rest_label.pack(pady=10)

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
        # Restore the homepage after the workout window closes.
        root.deiconify()
        root.lift()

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

    def ask_workout_feedback(result, completed_weight, completed_rest):
        easy = messagebox.askyesnocancel(
            "Workout Difficulty",
            "How did that workout feel?\n\nYes = Easy\nNo = Too hard\nCancel = Skip recommendations",
            parent=root
        )
        if easy is None:
            return

        old_sets = int(result["sets"])
        old_reps = int(result["reps_per_set"])
        old_rest = completed_rest

        if easy:
            suggested_sets = old_sets + 1
            suggested_reps = old_reps + 1
            suggested_rest = max(0, old_rest - 15)
            weight_advice = "Consider a higher weight next time. Scan its AprilTag to select it."
            heading = "You said the workout was easy."
        else:
            suggested_sets = max(1, old_sets - 1)
            suggested_reps = max(1, old_reps - 1)
            suggested_rest = old_rest + 15
            weight_advice = "Consider a lower weight next time. Scan its AprilTag to select it."
            heading = "You said the workout was too hard."

        advice = tk.Toplevel(root)
        advice.title("Next Workout Recommendations")
        advice.geometry("480x390")
        advice.configure(bg=LIGHT_GRAY)
        tk.Label(advice, text=heading, font=("Arial", 15, "bold"), bg=LIGHT_GRAY).pack(pady=12)
        tk.Label(advice, text=weight_advice, wraplength=430, bg=LIGHT_GRAY).pack(pady=6)

        fields = tk.Frame(advice, bg=LIGHT_GRAY)
        fields.pack(pady=10)
        tk.Label(fields, text="Sets:", bg=LIGHT_GRAY).grid(row=0, column=0, padx=8, pady=7, sticky="e")
        new_sets = make_entry(fields)
        new_sets.insert(0, str(suggested_sets))
        new_sets.grid(row=0, column=1)
        tk.Label(fields, text="Reps per set:", bg=LIGHT_GRAY).grid(row=1, column=0, padx=8, pady=7, sticky="e")
        new_reps = make_entry(fields)
        new_reps.insert(0, str(suggested_reps))
        new_reps.grid(row=1, column=1)
        tk.Label(fields, text="Rest seconds:", bg=LIGHT_GRAY).grid(row=2, column=0, padx=8, pady=7, sticky="e")
        new_rest = make_entry(fields)
        new_rest.insert(0, str(suggested_rest))
        new_rest.grid(row=2, column=1)

        def save_recommendations():
            try:
                sets_value = int(new_sets.get())
                reps_value = int(new_reps.get())
                rest_value = int(new_rest.get())
            except ValueError:
                messagebox.showerror("Invalid Settings", "Enter whole numbers for sets, reps, and rest.", parent=advice)
                return
            if sets_value < 1 or reps_value < 1 or rest_value < 0:
                messagebox.showerror("Invalid Settings", "Sets and reps must be at least 1; rest cannot be negative.", parent=advice)
                return
            workout_settings[current_user] = {"sets": sets_value, "reps": reps_value, "rest": rest_value}
            messagebox.showinfo("Saved", "These settings will be filled in for your next workout. Weight must still be selected with an AprilTag.", parent=advice)
            advice.destroy()

        make_button(advice, "Save for Next Workout", save_recommendations).pack(pady=10)
        make_button(advice, "Close", advice.destroy).pack(pady=4)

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
            text="Set " + str(status["current_set"]) + " of " + str(status["total_sets"]) +
            " | Valid reps: " + str(status["valid_reps"]) + "/" + str(status["target_reps"]) +
            " | Invalid attempts this set: " + str(status["invalid_attempts"])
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
            completed_rest = int(rest_entry.get())
            completed_weight = detected_weight["value"]
            close_window()
            ask_workout_feedback(result, completed_weight, completed_rest)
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
        play_exercise_video(exercise_box.get())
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

        # Use the webcam (camera 0).
        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not camera.isOpened():
            camera.release()
            messagebox.showerror("Camera Error", "Could not open camera 1 or camera 0.", parent=window)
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

    def unlock_and_reset_password():
        selected = table.selection()

        if not selected:
            messagebox.showerror("Select Account", "Select a regular user account first.")
            return

        username = table.item(selected[0], "values")[0]
        accounts = read_accounts()

        for account in accounts:
            if account["username"] == username:
                if account["role"] != "user":
                    messagebox.showerror("Not a User Account", "Select a regular user account, not an administrator.")
                    return
                new_password = generate_password()
                account["locked"] = False
                account["attempts"] = 0
                account["password"] = new_password
                save_accounts(accounts)
                messagebox.showinfo(
                    "Account Reset",
                    "Account unlocked for " + username + ".\n\nNew password: " + new_password +
                    "\n\nGive this password to the user. They can change it after logging in."
                )
                show_admin()
                return

    make_button(root, "Unlock User", unlock_and_reset_password).pack(pady=5)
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

# Reset failed login attempts when the program starts
accounts = read_accounts()
for account in accounts:
    if not account["locked"]:
        account["attempts"] = 0
save_accounts(accounts)

show_home()
root.mainloop()