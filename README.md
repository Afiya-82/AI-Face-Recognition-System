
# Face Recognition Attendance System 

## Description
A facial recognition-based attendance tracking system built with Python, Flask, and OpenCV. Perfect for organizations looking to automate their attendance process using face detection and recognition technology.

## Features
- Face detection and recognition for attendance tracking
- Real-time webcam integration
- User registration with facial data capture
- Daily attendance logging
- Admin panel for system management
- Multiple face detection capability
- Attendance history and reporting
- Web-based user interface

## Prerequisites
- Python 3.8 or higher
- Webcam
- Windows/Linux/Mac OS

## Installation

1. Clone the repository:
```bash
git clone [repository-url]
cd Face-Recognition-Attendance-System
```

2. Create a virtual environment:
```bash
python -m venv venv
```

3. Activate the virtual environment:
- On Windows:
```bash
venv\Scripts\activate
```
- On Linux/Mac:
```bash
source venv/bin/activate
```

4. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

1. Start the application:
```bash
python app.py
```

2. Open a web browser and navigate to:
```
http://localhost:1000
```

3. Register New Users:
   - Click "Register New User"
   - Enter username and ID
   - Follow the prompts to capture face data
   - The system will capture 50 images of your face

4. Take Attendance:
   - Click "Take Attendance"
   - Look at the camera
   - Press 'a' to mark attendance
   - Press 'q' to exit attendance mode

5. View Attendance:
   - The homepage displays today's attendance
   - Check attendance history in the dashboard
   - Admin can clear or manage attendance records

## Important Notes
- Ensure good lighting for accurate face detection
- Look directly at the camera during registration
- Keep face steady during capture
- One user can mark attendance once per day
- Press 'q' to quit camera windows
- Press 'a' to mark attendance when face is detected

## Contributing
Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

## License
[MIT](https://choosealicense.com/licenses/mit/)

