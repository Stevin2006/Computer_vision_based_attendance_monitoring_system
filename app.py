import streamlit as st
import cv2
import os
import numpy as np
import pandas as pd
from datetime import datetime, time
import io

# --- Page Configuration ---
st.set_page_config(
    page_title="Smart Attendance System",
    page_icon="👤",
    layout="centered",
    initial_sidebar_state="expanded"
)

# --- Constants and File Paths ---
HAAR_FILE = 'haarcascade_frontalface_default.xml'
DATASETS_DIR = 'datasets'
ATTENDANCE_FILE = 'attendance.csv'
CSV_HEADERS = ['Date', 'Name', 'Time', 'Status']
(WIDTH, HEIGHT) = (130, 100)

# --- Helper Functions ---

def mark_attendance(name):
    """
    Marks a person as 'PRESENT' for the current day if not already marked.
    """
    current_date = datetime.now().strftime('%Y-%m-%d')
    current_time = datetime.now().strftime('%H:%M:%S')
    
    df = pd.DataFrame()
    try:
        if os.path.exists(ATTENDANCE_FILE) and os.path.getsize(ATTENDANCE_FILE) > 0:
            df = pd.read_csv(ATTENDANCE_FILE)
        else:
            df = pd.DataFrame(columns=CSV_HEADERS)
            df.to_csv(ATTENDANCE_FILE, index=False)
    except Exception as e:
        st.error(f"Error reading attendance file: {e}")
        df = pd.DataFrame(columns=CSV_HEADERS)

    is_present_today = not df[(df['Name'] == name) & (df['Date'] == current_date)].empty
    
    if not is_present_today:
        new_entry = pd.DataFrame([[current_date, name, current_time, 'PRESENT']], columns=CSV_HEADERS)
        df = pd.concat([df, new_entry], ignore_index=True)
        df.to_csv(ATTENDANCE_FILE, index=False)
        st.toast(f"{name} marked PRESENT at {current_time}", icon='✅')

def generate_absentee_report():
    """
    Compares the full list of people with today's attendees and marks absentees.
    """
    if not os.path.isdir(DATASETS_DIR):
        st.error("Datasets directory not found. Cannot generate report.")
        return

    all_people = [d for d in os.listdir(DATASETS_DIR) if os.path.isdir(os.path.join(DATASETS_DIR, d))]
    
    df = pd.DataFrame()
    if os.path.exists(ATTENDANCE_FILE) and os.path.getsize(ATTENDANCE_FILE) > 0:
        df = pd.read_csv(ATTENDANCE_FILE)
    else:
        df = pd.DataFrame(columns=CSV_HEADERS)
        df.to_csv(ATTENDANCE_FILE, index=False)

    today_str = datetime.now().strftime('%Y-%m-%d')
    marked_today = df[df['Date'] == today_str]['Name'].tolist()
    absent_people = [p for p in all_people if p not in marked_today]

    if not absent_people:
        st.info("All registered individuals have been accounted for today.")
        return

    absentee_entries = []
    for person in absent_people:
        absentee_entries.append([today_str, person, 'N/A', 'ABSENT'])
    
    absentee_df = pd.DataFrame(absentee_entries, columns=CSV_HEADERS)
    final_df = pd.concat([df, absentee_df], ignore_index=True)
    final_df.to_csv(ATTENDANCE_FILE, index=False)
    
    st.success(f"Marked {len(absent_people)} person(s) as ABSENT for {today_str}.")

@st.cache_resource
def train_model():
    """Trains the face recognition model on the available datasets."""
    st.info("Training the model... This may take a moment.", icon="⏳")
    (images, labels, names, id_map) = ([], [], {}, 0)
    
    if not os.path.isdir(DATASETS_DIR):
        return None, {}

    for (subdirs, dirs, files) in os.walk(DATASETS_DIR):
        for subdir in dirs:
            names[id_map] = subdir
            subjectpath = os.path.join(DATASETS_DIR, subdir)
            for filename in os.listdir(subjectpath):
                path = os.path.join(subjectpath, filename)
                label = id_map
                images.append(cv2.imread(path, 0))
                labels.append(int(label))
            id_map += 1

    if not images:
        return None, {}

    (images, labels) = [np.array(lis) for lis in [images, labels]]
    
    model = cv2.face.LBPHFaceRecognizer_create()
    model.train(images, labels)
    st.success("Model trained successfully!", icon="🎉")
    return model, names

# --- Streamlit UI ---
st.title("👤 Smart Attendance System")
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Mark Attendance", "Add New Person"])

if page == "Add New Person":
    st.header("Create Dataset")
    person_name = st.text_input("Enter Person's Name", key="person_name_input")
    
    if st.button("Start Capturing", key="start_capture_btn"):
        if not person_name:
            st.error("Please enter a name for the person.")
        elif ',' in person_name:
            st.error("Name cannot contain commas.")
        else:
            sub_data_path = os.path.join(DATASETS_DIR, person_name)
            if not os.path.isdir(sub_data_path):
                os.makedirs(sub_data_path)
            
            face_cascade = cv2.CascadeClassifier(HAAR_FILE)
            # --- NEW: Added a check to ensure the cascade file loaded ---
            if face_cascade.empty():
                st.error(f"Failed to load Haar Cascade file: {HAAR_FILE}. Make sure it's in the same folder as the app.")
            else:
                st.info("Get ready... Look at the camera.")
                webcam = cv2.VideoCapture(0)
                progress_bar = st.progress(0, text="Starting capture...")
                frame_placeholder = st.empty()

                for count in range(1, 101):
                    ret, im = webcam.read()
                    if not ret: break
                    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                    faces = face_cascade.detectMultiScale(gray, 1.3, 4)
                    
                    for (x, y, w, h) in faces:
                        cv2.rectangle(im, (x, y), (x + w, y + h), (255, 0, 0), 2)
                        face = gray[y:y + h, x:x + w]
                        face_resize = cv2.resize(face, (WIDTH, HEIGHT))
                        cv2.imwrite(f'{sub_data_path}/{count}.png', face_resize)
                    
                    frame_placeholder.image(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), channels="RGB")
                    progress_bar.progress(count / 100, text=f"Capturing image {count}/100")
                
                webcam.release()
                cv2.destroyAllWindows()
                st.success(f"Dataset for '{person_name}' created!")
                st.cache_resource.clear()

elif page == "Mark Attendance":
    st.header("Attendance System")
    
    if 'run_attendance' not in st.session_state:
        st.session_state.run_attendance = False

    st.sidebar.subheader("Automatic Schedule")
    schedule_enabled = st.sidebar.checkbox("Enable Schedule")

    if schedule_enabled:
        start_time = st.sidebar.time_input("Start Time", value=time(9, 0))
        stop_time = st.sidebar.time_input("Stop Time", value=time(17, 0))
        current_time = datetime.now().time()
        
        if start_time <= current_time < stop_time:
            st.session_state.run_attendance = True
            st.sidebar.success(f"Monitoring active until {stop_time.strftime('%H:%M')}.")
        else:
            st.session_state.run_attendance = False
            st.sidebar.warning(f"Monitoring inactive. Starts at {start_time.strftime('%H:%M')}.")
    else:
        col1, col2 = st.columns(2)
        if col1.button("Start Attendance", key="start_btn"): st.session_state.run_attendance = True
        if col2.button("Stop Attendance", key="stop_btn"): st.session_state.run_attendance = False

    model, names = train_model()

    if model is not None and st.session_state.run_attendance:
        face_cascade = cv2.CascadeClassifier(HAAR_FILE)
        # --- NEW: Added a check here as well ---
        if face_cascade.empty():
            st.error(f"Failed to load Haar Cascade file: {HAAR_FILE}.")
        else:
            st.info("Attendance system is running...")
            webcam = cv2.VideoCapture(0)
            frame_placeholder = st.empty()
            
            while st.session_state.run_attendance:
                ret, im = webcam.read()
                if not ret: break
                gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.3, 5)

                for (x, y, w, h) in faces:
                    face = gray[y:y + h, x:x + w]
                    face_resize = cv2.resize(face, (WIDTH, HEIGHT))
                    prediction = model.predict(face_resize)
                    cv2.rectangle(im, (x, y), (x + w, y + h), (0, 255, 0), 3)
                    
                    if prediction[1] < 80:
                        name = names[prediction[0]]
                        mark_attendance(name)
                        text = f'{name} ({prediction[1]:.2f})'
                        color = (0, 255, 0)
                    else:
                        text = f'Unknown ({prediction[1]:.2f})'
                        color = (0, 0, 255)
                    cv2.putText(im, text, (x - 10, y - 10), cv2.FONT_HERSHEY_PLAIN, 1, color, 2)
                
                frame_placeholder.image(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), channels="RGB")
                
                if schedule_enabled and datetime.now().time() >= stop_time:
                    st.session_state.run_attendance = False
                    st.rerun()

            webcam.release()
            cv2.destroyAllWindows()
            st.info("Attendance system stopped.")
    
    st.subheader("Daily Report")
    if st.button("Mark Absentees for Today"):
        generate_absentee_report()

    st.subheader("Attendance Log")
    
    def to_excel(df):
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name='Attendance')
        return output.getvalue()

    if os.path.exists(ATTENDANCE_FILE):
        try:
            attendance_df = pd.read_csv(ATTENDANCE_FILE)
            
            def style_status(val):
                color = 'green' if val == 'PRESENT' else 'red'
                return f'color: {color}'
            
            st.dataframe(
                attendance_df.sort_values(by=['Date', 'Time'], ascending=False).style.applymap(style_status, subset=['Status']),
                use_container_width=True
            )

            st.download_button(
                label="📥 Download Log as Excel",
                data=to_excel(attendance_df),
                file_name=f'attendance_log_{datetime.now().strftime("%Y-%m-%d")}.xlsx',
                mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
            )
        except (pd.errors.EmptyDataError, KeyError):
            st.error("The attendance log seems to have a format error. Please delete 'attendance.csv' and restart.")
    else:
        st.write("No attendance has been recorded yet.")