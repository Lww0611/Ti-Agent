-- MySQL 初始化脚本（与 docs/03_数据库设计.md、database/models.py 一致）
-- 使用前请先创建数据库：CREATE DATABASE titanium_agent CHARACTER SET utf8mb4;

USE titanium_agent;

CREATE TABLE IF NOT EXISTS titanium_dataset (
    id BIGINT NOT NULL AUTO_INCREMENT PRIMARY KEY,
    Ti FLOAT NULL,
    Mo FLOAT NULL,
    Al FLOAT NULL,
    Sn FLOAT NULL,
    V FLOAT NULL,
    Zr FLOAT NULL,
    Cr FLOAT NULL,
    Nb FLOAT NULL,
    Ta FLOAT NULL,
    Fe FLOAT NULL,
    W FLOAT NULL,
    Si FLOAT NULL,
    O FLOAT NULL,
    C FLOAT NULL,
    N FLOAT NULL,
    H FLOAT NULL,
    Ni FLOAT NULL,
    Cu FLOAT NULL,
    B FLOAT NULL,
    Mn FLOAT NULL,
    Y FLOAT NULL,
    Zn FLOAT NULL,
    transition_temperature FLOAT NULL,
    process TEXT NULL,
    strength FLOAT NULL,
    elongation FLOAT NULL,
    source VARCHAR(255) NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS conversation_history (
    id BIGINT NOT NULL AUTO_INCREMENT PRIMARY KEY,
    session_id VARCHAR(64) NOT NULL,
    user_message TEXT NOT NULL,
    agent_response TEXT NOT NULL,
    create_time DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX ix_conversation_history_session_id (session_id),
    INDEX ix_conversation_history_session_create_time (session_id, create_time)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
