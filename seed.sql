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
CREATE TABLE reports (
    id VARCHAR(50) PRIMARY KEY,
    ip_address VARCHAR(45) NOT NULL,
    role VARCHAR(100) NOT NULL,
    role_confidence FLOAT NOT NULL,
    impact FLOAT NOT NULL,
    likelihood FLOAT NOT NULL,
    total_risk FLOAT NOT NULL,
    risk_class VARCHAR(20) NOT NULL,
    user_id INTEGER NOT NULL,
    generated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    json_path VARCHAR(255),
    pdf_path VARCHAR(255),

    CONSTRAINT fk_user
        FOREIGN KEY (user_id)
        REFERENCES users(id)
        ON DELETE CASCADE
);

-- ========================================
-- 4. Insert Default Admin User
-- ========================================
-- Password: admin123 (change before deploying to any shared environment)
INSERT INTO users (username, password) VALUES (
    'admin',
    'pbkdf2:sha256:600000$iUh7lT1MJcgxIana$b4c428b30627e400cdd7e3697b1769d7b84959f104a6246f5c269a6c1844cefd'
) ON CONFLICT (username) DO NOTHING;

-- ========================================
-- 5. Performance Indexes
-- ========================================
CREATE INDEX IF NOT EXISTS idx_reports_user      ON reports(user_id);
CREATE INDEX IF NOT EXISTS idx_reports_ip        ON reports(ip_address);
CREATE INDEX IF NOT EXISTS idx_reports_generated ON reports(generated_at DESC);

-- ========================================
-- 6. Verify
-- ========================================
SELECT 'Admin user created!' AS status;
SELECT id, username FROM users WHERE username = 'admin';
