-- seed.sql
-- Run this in PostgreSQL (psql, pgAdmin, or any client)
-- Connect as 'postgres' or a superuser

-- ========================================
-- 1. Drop tables if they exist (for reset)
-- ========================================
DROP TABLE IF EXISTS reports CASCADE;
DROP TABLE IF EXISTS users CASCADE;

-- ========================================
-- 2. Create Users Table
-- ========================================
CREATE TABLE users (
    id SERIAL PRIMARY KEY,
    username VARCHAR(80) UNIQUE NOT NULL,
    password VARCHAR(256) NOT NULL
);

-- ========================================
-- 3. Create Reports Table
-- ========================================
-- The schema of models.py, as the migrations leave it at their head
-- (b7c8d9e0f1a2). The migrations cannot build it from an empty database,
-- so this file does, and stamps alembic_version for later `flask db upgrade`.
CREATE TABLE reports (
    id VARCHAR(50) PRIMARY KEY,
    kind VARCHAR(30) NOT NULL,
    ip_address VARCHAR(45),
    role VARCHAR(100),
    role_confidence FLOAT,
    impact FLOAT,
    likelihood FLOAT,
    total_risk FLOAT,
    risk_class VARCHAR(20),
    cve_id VARCHAR(50),
    cwe_id VARCHAR(50),
    user_id INTEGER NOT NULL REFERENCES users(id),
    generated_at TIMESTAMP WITHOUT TIME ZONE,
    json_path VARCHAR(255),
    pdf_path VARCHAR(255)
);

DROP TABLE IF EXISTS alembic_version;
CREATE TABLE alembic_version (
    version_num VARCHAR(32) NOT NULL PRIMARY KEY
);
INSERT INTO alembic_version (version_num) VALUES ('b7c8d9e0f1a2');

-- ========================================
-- 4. Insert Default Admin User
-- ========================================
-- Password: admin123 (change before deploying to any shared environment)
INSERT INTO users (username, password) VALUES (
    'admin',
    'pbkdf2:sha256:600000$iUh7lT1MJcgxIana$b4c428b30627e400cdd7e3697b1769d7b84959f104a6246f5c269a6c1844cefd'
) ON CONFLICT (username) DO NOTHING;

-- ========================================
-- 5. Verify
-- ========================================
SELECT 'Admin user created!' AS status;
SELECT id, username FROM users WHERE username = 'admin';
