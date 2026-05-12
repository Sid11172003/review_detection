import mysql.connector

# CONNECTION
def get_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="Swati@9665",
        database="reviews_db",
        port=3307
    )

# INSERT (FULL MULTIMODAL + BEHAVIOR)
def insert_review(
    text,
    prediction,
    trust,
    sentiment,
    username,
    image_flag,
    review_length,
    user_activity,
    image_score
):
    conn = None
    cursor = None
    try:
        conn = get_connection()
        cursor = conn.cursor()

        query = """
        INSERT INTO reviews 
        (text, prediction, trust_score, sentiment, username, image_flag, review_length, user_activity, image_score)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """

        cursor.execute(query, (
            text,
            prediction,
            trust,
            sentiment,
            username,
            image_flag,
            review_length,
            user_activity,
            image_score
        ))

        conn.commit()

    except Exception as e:
        print("DB INSERT ERROR:", e)

    finally:
        if cursor is not None:
            cursor.close()
        if conn is not None:
            conn.close()

# FETCH ALL REVIEWS
def fetch_reviews():
    conn = None
    cursor = None
    try:
        conn = get_connection()
        cursor = conn.cursor(dictionary=True)

        query = "SELECT * FROM reviews ORDER BY created_at DESC"
        cursor.execute(query)

        data = cursor.fetchall()
        return data

    except Exception as e:
        print("DB FETCH ERROR:", e)
        return []

    finally:
        if cursor is not None:
            cursor.close()
        if conn is not None:
            conn.close()

# USER BEHAVIOR (COUNT REVIEWS)
def get_user_review_count(username):
    conn = None
    cursor = None
    try:
        conn = get_connection()
        cursor = conn.cursor()

        query = "SELECT COUNT(*) FROM reviews WHERE username = %s"
        cursor.execute(query, (username,))

        count = cursor.fetchone()[0]
        return count

    except Exception as e:
        print("USER COUNT ERROR:", e)
        return 0

    finally:
        if cursor is not None:
            cursor.close()
        if conn is not None:
            conn.close()