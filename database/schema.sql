DROP DATABASE IF EXISTS reviews_db;

CREATE DATABASE reviews_db;
USE reviews_db;

CREATE TABLE reviews (
    id INT AUTO_INCREMENT PRIMARY KEY,

    text TEXT,
    prediction VARCHAR(10),
    trust_score INT,

    sentiment FLOAT,

    username VARCHAR(100),

    image_flag INT,
    image_score FLOAT,

    review_length INT,
    user_activity INT,

    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);