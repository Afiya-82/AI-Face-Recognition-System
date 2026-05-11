import cv2
import os
import io
import csv
from flask import Flask, request, render_template, redirect, session, url_for, flash, Response
from datetime import date, datetime, timedelta
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd
import joblib
import time
import db
from face_utils import (
    check_face_similarity, validate_face_capture,
    get_face_embedding, compute_similarity
)

#VARIABLES
MESSAGE = "WELCOME  " \
          " Instruction: to register your attendence kindly click on 'a' on keyboard"

#### Defining Flask App
app = Flask(__name__)
app.secret_key = 'your_secret_key_here'  # Required for flash messages

#### Initialize database
db.init_db()

#### Saving Date today in 2 different formats
datetoday2 = date.today().strftime("%d-%B-%Y")

#### Create required directories
if not os.path.isdir('static'):
    os.makedirs('static')
if not os.path.isdir('static/faces'):
    os.makedirs('static/faces')

#### Initializing VideoCapture object to access WebCam
face_detector = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
try:
    cap = cv2.VideoCapture(1)
except:
    cap = cv2.VideoCapture(0)

# These directories are created at app startup now

#### Helper function to initialize camera with multiple indices
def initialize_camera():
    """Try to initialize camera with different indices"""
    for i in range(5):  # Try indices 0-4
        print(f"Trying camera index {i}")
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            # Test if we can read a frame
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                print(f"Successfully opened camera at index {i}")
                return cap
            else:
                cap.release()
        else:
            cap.release()
    
    print("Could not open any camera")
    return None

#### get a number of total registered users

def totalreg():
    return db.get_total_registered_users()

#### extract the face from an image
def extract_faces(img):
    try:
        if img is not None and len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            face_points = face_detector.detectMultiScale(gray, 1.3, 5)
            if len(face_points) > 0:
                return face_points
        return []
    except Exception as e:
        print(f"Error in face detection: {str(e)}")
        return []

#### Identify face using ML model
def identify_face(facearray):
    model = joblib.load('static/face_recognition_model.pkl')
    return model.predict(facearray)

#### A function which trains the model on all the faces available in faces folder
def train_model():
    faces = []
    labels = []
    userlist = os.listdir('static/faces')
    for user in userlist:
        for imgname in os.listdir(f'static/faces/{user}'):
            img = cv2.imread(f'static/faces/{user}/{imgname}')
            resized_face = cv2.resize(img, (50, 50))
            faces.append(resized_face.ravel())
            labels.append(user)
    faces = np.array(faces)
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(faces,labels)
    joblib.dump(knn,'static/face_recognition_model.pkl')

#### Extract info from today's attendance from database
def extract_attendance():
    records = db.get_today_attendance()
    names = [record[0] for record in records]  # username
    rolls = [record[1] for record in records]  # user_id
    times = [record[2] for record in records]  # check_in_time
    l = len(records)
    return names, rolls, times, l

#### Add Attendance of a specific user
def add_attendance(name):
    username = name.split('_')[0]
    userid = name.split('_')[1]
    
    if db.mark_attendance(username, userid):
        print(f"Attendance marked for {username}")
    else:
        print("User has already marked attendance for today")


def get_attendance_summary(days):
    start_date = (datetime.now() - timedelta(days=days-1)).strftime("%Y-%m-%d")
    daily_counts = db.get_attendance_counts_by_date_since(start_date)
    counts_map = {row[0]: row[1] for row in daily_counts}
    labels = []
    values = []
    start = datetime.now() - timedelta(days=days-1)
    for i in range(days):
        day = (start + timedelta(days=i)).strftime("%Y-%m-%d")
        labels.append(day)
        values.append(counts_map.get(day, 0))

    total_marks = sum(values)
    total_sessions = db.get_distinct_attendance_days_since(start_date)
    average_attendance = round(total_marks / total_sessions, 1) if total_sessions else 0
    return {
        'labels': labels,
        'counts': values,
        'total_marks': total_marks,
        'total_sessions': total_sessions,
        'average_attendance': average_attendance
    }


def get_low_attendance_students(days, threshold=75):
    start_date = (datetime.now() - timedelta(days=days-1)).strftime("%Y-%m-%d")
    total_sessions = db.get_distinct_attendance_days_since(start_date)
    users = db.get_user_present_day_counts_since(start_date)
    low_students = []
    for username, user_id, present_days in users:
        percentage = round((present_days / total_sessions) * 100, 1) if total_sessions else 0
        if total_sessions and percentage < threshold:
            low_students.append({
                'username': username,
                'user_id': user_id,
                'present_days': present_days,
                'percentage': percentage
            })
    return low_students, total_sessions


def build_home_context(names, rolls, times, l, mess=None):
    db.archive_old_attendance()
    total_today = len(names)
    weekly_summary = get_attendance_summary(7)
    monthly_summary = get_attendance_summary(30)
    weekly_low_students, weekly_sessions = get_low_attendance_students(7)
    monthly_low_students, monthly_sessions = get_low_attendance_students(30)
    registered_users = db.get_all_users()
    attendance_history = db.get_all_attendance_history()
    yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
    archived_yesterday = db.get_archived_attendance(yesterday)
    return {
        'names': names,
        'rolls': rolls,
        'times': times,
        'l': l,
        'total_today': total_today,
        'totalreg': totalreg(),
        'datetoday2': datetoday2,
        'mess': mess,
        'registered_users': registered_users,
        'attendance_history': attendance_history,
        'archived_yesterday': archived_yesterday,
        'weekly_summary': weekly_summary,
        'monthly_summary': monthly_summary,
        'weekly_low_students': weekly_low_students,
        'monthly_low_students': monthly_low_students,
        'weekly_sessions': weekly_sessions,
        'monthly_sessions': monthly_sessions,
    }


@app.route('/adminlogin', methods=['GET', 'POST'])
def admin_login():
    if request.method == 'POST':
        username = request.form.get('userName')
        password = request.form.get('password')
        
        # Simple hardcoded admin credentials (in production, use proper authentication)
        if username == 'admin' and password == 'admin123':
            session['admin_logged_in'] = True
            flash('Admin login successful!', 'success')
            return redirect('/admin/dashboard')
        else:
            flash('Invalid username or password!', 'error')
            return redirect('/adminlogin')
    
    return render_template('adminlogin.html')


@app.route('/admin/dashboard')
def admin_dashboard():
    if not session.get('admin_logged_in'):
        flash('Please login first!', 'error')
        return redirect('/adminlogin')
    
    # Get all data for admin dashboard
    names, rolls, times, l = extract_attendance()
    total_today = len(names)
    weekly_summary = get_attendance_summary(7)
    monthly_summary = get_attendance_summary(30)
    weekly_low_students, weekly_sessions = get_low_attendance_students(7)
    monthly_low_students, monthly_sessions = get_low_attendance_students(30)
    registered_users = db.get_all_users()
    attendance_history = db.get_all_attendance_history()
    yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
    archived_yesterday = db.get_attendance_for_date(yesterday)
    
    return render_template('admin.html',
                         names=names,
                         rolls=rolls,
                         times=times,
                         l=l,
                         total_today=total_today,
                         totalreg=totalreg(),
                         datetoday2=datetoday2,
                         registered_users=registered_users,
                         attendance_history=attendance_history,
                         archived_yesterday=archived_yesterday,
                         weekly_summary=weekly_summary,
                         monthly_summary=monthly_summary,
                         weekly_low_students=weekly_low_students,
                         monthly_low_students=monthly_low_students,
                         weekly_sessions=weekly_sessions,
                         monthly_sessions=monthly_sessions)


@app.route('/admin/logout')
def admin_logout():
    session.pop('admin_logged_in', None)
    flash('Admin logged out successfully!', 'success')
    return redirect(url_for('home'))


@app.route('/analytics')
def analytics():
    weekly_summary = get_attendance_summary(7)
    monthly_summary = get_attendance_summary(30)
    weekly_low_students, weekly_sessions = get_low_attendance_students(7)
    monthly_low_students, monthly_sessions = get_low_attendance_students(30)
    user_attendance = db.get_user_present_day_counts_since((datetime.now() - timedelta(days=29)).strftime("%Y-%m-%d"))
    user_percentages = [
        {
            'username': username,
            'user_id': user_id,
            'present_days': present_days,
            'percentage': round((present_days / monthly_sessions) * 100, 1) if monthly_sessions else 0
        }
        for username, user_id, present_days in user_attendance
    ]
    return render_template(
        'analytics.html',
        weekly_summary=weekly_summary,
        monthly_summary=monthly_summary,
        weekly_low_students=weekly_low_students,
        monthly_low_students=monthly_low_students,
        user_percentages=user_percentages,
        weekly_sessions=weekly_sessions,
        monthly_sessions=monthly_sessions
    )


@app.route('/analytics/export')
def analytics_export():
    period = request.args.get('period', 'monthly')
    threshold = float(request.args.get('threshold', 75))
    days = 30 if period == 'monthly' else 7
    low_students, sessions = get_low_attendance_students(days, threshold)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['Username', 'User ID', 'Days Present', 'Percentage', 'Period'])
    for student in low_students:
        writer.writerow([student['username'], student['user_id'], student['present_days'], student['percentage'], period])
    output.seek(0)
    return Response(
        output.getvalue(),
        mimetype='text/csv',
        headers={'Content-Disposition': f'attachment; filename=low_attendance_{period}.csv'}
    )


################## ROUTING FUNCTIONS ##############################

#### Our main page
@app.route('/')
def home():
    # Archive yesterday's attendance at midnight before showing history
    db.archive_old_attendance()

    # Get today's attendance
    names, rolls, times, l = extract_attendance()
    total_today = len(names)
    
    # Analytics: weekly and monthly summaries
    weekly_summary = get_attendance_summary(7)
    monthly_summary = get_attendance_summary(30)
    weekly_low_students, weekly_sessions = get_low_attendance_students(7)
    monthly_low_students, monthly_sessions = get_low_attendance_students(30)
    
    # Get all registered users
    registered_users = db.get_all_users()
    
    # Get all attendance history
    attendance_history = db.get_all_attendance_history()
    # Get yesterday's archived attendance for history display
    yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
    archived_yesterday = db.get_archived_attendance(yesterday)
    
    return render_template('home.html',
                         names=names,
                         rolls=rolls,
                         times=times,
                         l=l,
                         total_today=total_today,
                         totalreg=totalreg(),
                         datetoday2=datetoday2,
                         mess=MESSAGE,
                         registered_users=registered_users,
                         attendance_history=attendance_history,
                         archived_yesterday=archived_yesterday,
                         weekly_summary=weekly_summary,
                         monthly_summary=monthly_summary,
                         weekly_low_students=weekly_low_students,
                         monthly_low_students=monthly_low_students,
                         weekly_sessions=weekly_sessions,
                         monthly_sessions=monthly_sessions)


#### This function will run when we click on Take Attendance Button
@app.route('/clear-attendance', methods=['POST'])
def clear_attendance():
    if db.clear_today_attendance():
        flash('Today\'s attendance has been cleared', 'success')
    else:
        flash('Failed to clear attendance', 'error')
    return redirect(url_for('home'))

@app.route('/start',methods=['GET'])
def start():
    # Archive old attendance records before starting new session
    db.archive_old_attendance()
    ATTENDENCE_MARKED = False
    if 'face_recognition_model.pkl' not in os.listdir('static'):
        names, rolls, times, l = extract_attendance()
        MESSAGE = 'This face is not registered with us , kindly register yourself first'
        print("face not in database, need to register")
        return render_template('home.html', **build_home_context(names, rolls, times, l, MESSAGE))
        # return render_template('home.html',totalreg=totalreg(),datetoday2=datetoday2,mess='There is no trained model in the static folder. Please add a new face to continue.')

    cap = initialize_camera()
    if cap is None:
        names, rolls, times, l = extract_attendance()
        MESSAGE = 'Camera not accessible. Please check camera connection and permissions.'
        print("Camera not accessible")
        return render_template('home.html', **build_home_context(names, rolls, times, l, MESSAGE))
    
    ret = True
    failed_attempts = 0
    max_failed_attempts = 50  # Give up after 50 failed frame captures
    
    while True:
        # Read a frame from the camera
        ret, frame = cap.read()
        if not ret or frame is None or frame.size == 0:
            failed_attempts += 1
            print(f"Failed to capture frame from camera (attempt {failed_attempts}/{max_failed_attempts})")
            
            if failed_attempts >= max_failed_attempts:
                cap.release()
                cv2.destroyAllWindows()
                names, rolls, times, l = extract_attendance()
                MESSAGE = 'Unable to capture camera frames. Please check camera connection and try again.'
                print("Too many failed attempts, giving up")
                return render_template('home.html', **build_home_context(names, rolls, times, l, MESSAGE))
            
            continue
        
        # Convert the frame to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces in the grayscale frame
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        
        # Draw rectangles around the detected faces
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            face = cv2.resize(frame[y:y+h,x:x+w], (50, 50))
            identified_person = identify_face(face.reshape(1,-1))[0]
            cv2.putText(frame, f'{identified_person}', (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 20), 2)
            
            # Auto-mark attendance when face is detected (for web deployment)
            # In a web app, we can't wait for key presses, so mark automatically
            if not ATTENDENCE_MARKED:
                add_attendance(identified_person)
                current_time_ = datetime.now().strftime("%H:%M:%S")
                print(f"attendance marked for {identified_person}, at {current_time_} ")
                ATTENDENCE_MARKED = True
                cv2.putText(frame, 'ATTENDANCE MARKED!', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                # Wait a moment to show the confirmation
                cv2.waitKey(2000)  # Show for 2 seconds
                break
        if ATTENDENCE_MARKED:
            # Attendance marked, wait a moment then exit
            cv2.waitKey(1000)  # Wait 1 second
            break

        # Display the resulting frame
        cv2.imshow('Attendance Check - Face detected, marking attendance automatically', frame)
        
        # Exit after 10 seconds if no face detected, or immediately after marking
        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    names, rolls, times, l = extract_attendance()
    MESSAGE = 'Attendence taken successfully'
    print("attendence registered")
    return render_template('home.html', **build_home_context(names, rolls, times, l, MESSAGE))

@app.route('/add',methods=['GET','POST'])
def add():
    newusername = request.form['newusername']
    newuserid = request.form['newuserid']
    print(f"[app] add(): received newusername={newusername!r}, newuserid={newuserid!r}")
    
    # Check if username already exists with a different ID
    if db.check_username_exists(newusername):
        flash(f'Username "{newusername}" is already registered!', 'error')
        return redirect(url_for('home'))
    
    # First try to add user to database
    ok = db.add_user(newusername, newuserid)
    print(f"[app] add(): db.add_user returned {ok}")
    if not ok:
        flash('User ID already exists!', 'error')
        return redirect(url_for('home'))
    
    userimagefolder = 'static/faces/'+newusername+'_'+str(newuserid)
    if not os.path.isdir(userimagefolder):
        os.makedirs(userimagefolder)
        
    # For storing temporary validation images
    temp_folder = 'static/temp_faces'
    if not os.path.isdir(temp_folder):
        os.makedirs(temp_folder)
    
    cap = initialize_camera()
    if cap is None:
        flash('Camera not accessible. Please check camera connection and permissions.', 'error')
        return redirect(url_for('home'))
    
    i,j = 0,0
    validation_images = []
    duplicate_face_detected = False
    while 1:
        ret, frame = cap.read()
        if not ret or frame is None or frame.size == 0:
            print("Failed to capture frame")
            continue
            
        # Validate face quality
        is_valid, error_msg = validate_face_capture(frame, face_detector)
        faces = extract_faces(frame)
        
        if is_valid and len(faces) > 0:
            for (x,y,w,h) in faces:
                cv2.rectangle(frame,(x, y), (x+w, y+h), (255, 0, 20), 2)
                cv2.putText(frame,f'Images Captured: {i}/50',(30,30),cv2.FONT_HERSHEY_SIMPLEX,1,(255, 0, 20),2,cv2.LINE_AA)
                
                if j%10==0:
                    face_img = frame[y:y+h,x:x+w]
                    if face_img.size > 0:
                        # Check for similar faces before saving
                        is_similar, similar_user = check_face_similarity(
                            face_img,
                            'static/faces',
                            threshold=0.85,
                            exclude_user=newusername+'_'+str(newuserid)
                        )
                        
                        if is_similar:
                            duplicate_face_detected = True
                            cap.release()
                            cv2.destroyAllWindows()
                            if os.path.exists(userimagefolder):
                                import shutil
                                shutil.rmtree(userimagefolder)
                            db.delete_user(newuserid)
                            print(f"[app] add(): Removed user {newuserid} due to similarity to {similar_user}")
                            flash(f'Face already registered under different name! Similar to user: {similar_user}', 'error')
                            return redirect(url_for('home'))
                        
                        # Save the image
                        name = newusername+'_'+str(i)+'.jpg'
                        cv2.imwrite(userimagefolder+'/'+name, face_img)
                        validation_images.append(face_img)
                        i+=1
                j+=1
        else:
            error_text = error_msg if error_msg else "No face detected"
            cv2.putText(frame, error_text,(30,30),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2,cv2.LINE_AA)
        
        if j==500 or i>=50:  # Stop if we've captured enough images
            break
            
        cv2.imshow('Adding new User',frame)
        if cv2.waitKey(1)==27:  # ESC key
            break
            
    cap.release()
    cv2.destroyAllWindows()
    
    # Final validation - check if all captured faces are of the same person
    if len(validation_images) > 1:
        base_embedding = get_face_embedding(validation_images[0])
        for face_img in validation_images[1:]:
            similarity = compute_similarity(base_embedding, get_face_embedding(face_img))
            if similarity < 0.85:  # Threshold for same person
                # Clean up
                if os.path.exists(userimagefolder):
                    import shutil
                    shutil.rmtree(userimagefolder)
                db.delete_user(newuserid)
                flash('Inconsistent face captures detected. Please try again and keep your face steady.', 'error')
                return redirect(url_for('home'))
    cap.release()
    cv2.destroyAllWindows()
    print('Training Model')
    train_model()
    # Retrain model completed, show success and redirect to home so the
    # registered users list (from the database) refreshes.
    flash('User added successfully', 'success')
    return redirect(url_for('home'))


@app.route('/admin/erase-all', methods=['POST'])
def admin_erase_all():
    """Admin-only endpoint to erase all user and attendance data and face images.

    For safety this endpoint requires a POST form field `confirm` with value `ERASE_ALL`.
    """
    # Erase functionality is disabled by default to prevent accidental data loss.
    # To enable erasing you must explicitly set app.config['ALLOW_ERASE'] = True
    # in a secure environment (not recommended for production).
    if not app.config.get('ALLOW_ERASE', False):
        flash('Erase functionality is disabled. Contact administrator to enable.', 'error')
        return redirect(url_for('home'))

    confirm = request.form.get('confirm', '')
    if confirm != 'ERASE_ALL':
        flash('Invalid confirmation token. To erase data submit confirm=ERASE_ALL.', 'error')
        return redirect(url_for('home'))

    # Erase DB data
    ok_db = db.erase_all_data()

    # Remove face images and model
    import shutil
    faces_dir = os.path.join('static', 'faces')
    model_file = os.path.join('static', 'face_recognition_model.pkl')
    try:
        if os.path.isdir(faces_dir):
            shutil.rmtree(faces_dir)
        os.makedirs(faces_dir, exist_ok=True)
        if os.path.isfile(model_file):
            os.remove(model_file)
    except Exception as e:
        flash(f'Data erased from DB={ok_db}, but failed to clean files: {e}', 'error')
        return redirect(url_for('home'))

    flash('All users, attendance and face images have been erased.', 'success')
    return redirect(url_for('home'))
    # return render_template('home.html',names=names,rolls=rolls,times=times,l=l,totalreg=totalreg(),datetoday2=datetoday2)

#### Our main function which runs the Flask App
app.run(debug=True,port=1000)
if __name__ == '__main__':
    pass
#### This function will run when we add a new user
