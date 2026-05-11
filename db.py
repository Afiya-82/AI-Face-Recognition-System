import sqlite3
from datetime import datetime, timedelta

def init_db():
    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()

    # Create users table
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY,
            username TEXT NOT NULL,
            user_id TEXT NOT NULL UNIQUE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # Create attendance table (will create without 'archived' for older DBs)
    c.execute('''
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY,
            user_id TEXT NOT NULL,
            check_in_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            date TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (user_id),
            UNIQUE(user_id, date)
        )
    ''')

    # Ensure schema contains 'archived' column. If the DB was created earlier without
    # this column, add it using ALTER TABLE. This is a safe migration that preserves data.
    try:
        c.execute("PRAGMA table_info('attendance')")
        cols = [row[1] for row in c.fetchall()]
        if 'archived' not in cols:
            c.execute("ALTER TABLE attendance ADD COLUMN archived INTEGER DEFAULT 0")
    except Exception:
        # If anything goes wrong, continue — the app can still operate, but archive features may be limited
        pass

    conn.commit()
    conn.close()

def add_user(username, user_id):
    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()
    try:
        c.execute('INSERT INTO users (username, user_id) VALUES (?, ?)', 
                 (username, user_id))
        conn.commit()
        print(f"[db] add_user: inserted username={username!r}, user_id={user_id!r}")
        return True
    except sqlite3.IntegrityError:
        print(f"[db] add_user: IntegrityError for username={username!r}, user_id={user_id!r}")
        return False
    finally:
        conn.close()

def mark_attendance(username, user_id):
    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()
    today = datetime.now().strftime("%Y-%m-%d")
    current_time = datetime.now().strftime("%H:%M:%S")
    
    try:
        c.execute('''
            INSERT INTO attendance (user_id, check_in_time, date)
            VALUES (?, ?, ?)
        ''', (user_id, current_time, today))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        # User already marked attendance today
        return False
    except Exception as e:
        # Log unexpected errors for debugging
        print(f"mark_attendance error: {e}")
        return False
    finally:
        conn.close()

def get_today_attendance():
    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()
    today = datetime.now().strftime("%Y-%m-%d")
    
    # Use LEFT JOIN so we still return attendance rows even if the users table
    # doesn't contain a matching user record (helps surface issues where the
    # user was not written to users table during registration).
    c.execute('''
        SELECT COALESCE(u.username, a.user_id) AS username, a.user_id, a.check_in_time
        FROM attendance a
        LEFT JOIN users u ON a.user_id = u.user_id
        WHERE a.date = ?
        ORDER BY a.check_in_time DESC
    ''', (today,))
    
    attendance_records = c.fetchall()
    conn.close()
    return attendance_records

def get_attendance_for_date(date):
    """Get attendance records for a specific date"""
    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()
    
    c.execute('''
        SELECT COALESCE(u.username, a.user_id) AS username, a.user_id, a.check_in_time
        FROM attendance a
        LEFT JOIN users u ON a.user_id = u.user_id
        WHERE a.date = ?
        ORDER BY a.check_in_time DESC
    ''', (date,))
    
    attendance_records = c.fetchall()
    conn.close()
    return attendance_records

def get_total_registered_users():
    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()
    c.execute('SELECT COUNT(*) FROM users')
    count = c.fetchone()[0]
    conn.close()
    return count

def get_user_by_id(user_id):
    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()
    c.execute('SELECT username, user_id FROM users WHERE user_id = ?', (user_id,))
    user = c.fetchone()
    conn.close()
    return user

def get_all_users():
    """Get all registered users with their registration date"""
    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()
    c.execute('''
        SELECT username, user_id, created_at 
        FROM users 
        ORDER BY created_at DESC
    ''')
    users = c.fetchall()
    conn.close()
    return users

def get_user_attendance_history(user_id):
    """Get attendance history for a specific user"""
    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()
    c.execute('''
        SELECT date, check_in_time
        FROM attendance
        WHERE user_id = ?
        ORDER BY date DESC, check_in_time DESC
    ''', (user_id,))
    history = c.fetchall()
    conn.close()
    return history

def get_all_attendance_history():
    """Get all attendance records with user details"""
    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()
    c.execute('''
        SELECT 
            u.username,
            u.user_id,
            a.date,
            a.check_in_time,
            a.archived
        FROM attendance a
        JOIN users u ON a.user_id = u.user_id
        ORDER BY a.date DESC, a.check_in_time DESC
    ''')
    history = c.fetchall()
    conn.close()
    return history

def clear_today_attendance():
    """Clear all attendance records for today"""
    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()
    today = datetime.now().strftime("%Y-%m-%d")
    try:
        c.execute('DELETE FROM attendance WHERE date = ?', (today,))
        conn.commit()
        return True
    except sqlite3.Error:
        return False
    finally:
        conn.close()

def archive_old_attendance():
    """Archive attendance records older than 24 hours"""
    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()
    yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
    
    try:
        # Update records older than 24 hours to archived status
        c.execute('''
            UPDATE attendance 
            SET archived = 1 
            WHERE date < ? AND archived = 0
        ''', (yesterday,))
        
        conn.commit()
        return True
    except sqlite3.Error:
        return False
    finally:
        conn.close()

def get_archived_attendance(date=None):
    """Get archived attendance records for a specific date or all archived records"""
    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()
    
    if date:
        c.execute('''
            SELECT 
                u.username,
                u.user_id,
                a.date,
                a.check_in_time
            FROM attendance a
            JOIN users u ON a.user_id = u.user_id
            WHERE a.archived = 1 AND a.date = ?
            ORDER BY a.check_in_time
        ''', (date,))
    else:
        c.execute('''
            SELECT 
                u.username,
                u.user_id,
                a.date,
                a.check_in_time
            FROM attendance a
            JOIN users u ON a.user_id = u.user_id
            WHERE a.archived = 1
            ORDER BY a.date DESC, a.check_in_time
        ''')
    
    records = c.fetchall()
    conn.close()
    return records


def get_attendance_counts_by_date_since(start_date):
    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()
    c.execute('''
        SELECT date, COUNT(DISTINCT user_id) AS attendance_count
        FROM attendance
        WHERE date >= ?
        GROUP BY date
        ORDER BY date ASC
    ''', (start_date,))
    records = c.fetchall()
    conn.close()
    return records


def get_user_present_day_counts_since(start_date):
    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()
    c.execute('''
        SELECT u.username, u.user_id, COUNT(DISTINCT a.date) AS present_days
        FROM users u
        LEFT JOIN attendance a ON u.user_id = a.user_id AND a.date >= ?
        GROUP BY u.user_id
        ORDER BY u.username ASC
    ''', (start_date,))
    records = c.fetchall()
    conn.close()
    return records


def get_distinct_attendance_days_since(start_date):
    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()
    c.execute('SELECT COUNT(DISTINCT date) FROM attendance WHERE date >= ?', (start_date,))
    count = c.fetchone()[0]
    conn.close()
    return count


def check_username_exists(username):
    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()
    c.execute('SELECT COUNT(*) FROM users WHERE username = ?', (username,))
    count = c.fetchone()[0]
    conn.close()
    return count > 0

def delete_user(user_id):
    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()
    try:
        c.execute('DELETE FROM users WHERE user_id = ?', (user_id,))
        conn.commit()
        return True
    except sqlite3.Error:
        return False
    finally:
        conn.close()

def erase_all_data():
    """Erase all users and attendance rows from the database.

    This does NOT remove the database file itself, only clears tables. Use with caution.
    """
    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()
    try:
        c.execute('DELETE FROM attendance')
        c.execute('DELETE FROM users')
        conn.commit()
        return True
    except sqlite3.Error:
        return False
    finally:
        conn.close()