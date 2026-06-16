<template>
  <el-container class="app-layout">
    <el-aside width="240px" class="aside">
      <div class="brand">
        <span class="brand-icon">Ti</span>
        <div class="brand-text">
          <span class="brand-title">钛合金智能设计</span>
          <span class="brand-sub">Agent Platform</span>
        </div>
      </div>
      <el-menu
        class="side-menu"
        :default-active="$route.path"
        router
        background-color="transparent"
        text-color="#9aa0a6"
        active-text-color="#ffffff"
      >
        <el-menu-item index="/chat">
          <el-icon><ChatDotRound /></el-icon>
          <span>Agent 对话</span>
        </el-menu-item>
        <el-menu-item index="/dataset">
          <el-icon><DataAnalysis /></el-icon>
          <span>数据可视化</span>
        </el-menu-item>
        <el-menu-item index="/history">
          <el-icon><Clock /></el-icon>
          <span>历史记录</span>
        </el-menu-item>
      </el-menu>
    </el-aside>
    <el-main class="main">
      <router-view />
    </el-main>
  </el-container>
</template>

<script setup>
import { ChatDotRound, DataAnalysis, Clock } from '@element-plus/icons-vue'
</script>

<style scoped>
.app-layout {
  height: 100vh;
  overflow: hidden;
}

.aside {
  background: var(--app-sidebar);
  border-right: none;
  display: flex;
  flex-direction: column;
}

.brand {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 24px 20px;
  border-bottom: 1px solid rgba(255, 255, 255, 0.08);
}

.brand-icon {
  width: 40px;
  height: 40px;
  border-radius: 10px;
  background: linear-gradient(135deg, #6366f1, #8b5cf6);
  color: #fff;
  font-size: 14px;
  font-weight: 700;
  display: flex;
  align-items: center;
  justify-content: center;
  letter-spacing: 0.02em;
}

.brand-text {
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.brand-title {
  font-size: 15px;
  font-weight: 600;
  color: var(--app-sidebar-text);
  line-height: 1.3;
}

.brand-sub {
  font-size: 11px;
  color: var(--app-sidebar-muted);
  letter-spacing: 0.04em;
  text-transform: uppercase;
}

.side-menu {
  border-right: none;
  padding: 12px 10px;
  flex: 1;
}

.side-menu :deep(.el-menu-item) {
  border-radius: var(--app-radius-sm);
  margin-bottom: 4px;
  height: 44px;
}

.side-menu :deep(.el-menu-item.is-active) {
  background: var(--app-sidebar-active) !important;
  color: #fff !important;
}

.side-menu :deep(.el-menu-item:hover) {
  background: rgba(255, 255, 255, 0.06) !important;
}

.main {
  background: var(--app-bg);
  padding: 20px 28px;
  overflow: hidden;
  display: flex;
  flex-direction: column;
  min-height: 0;
}

.main :deep(> *) {
  flex: 1;
  min-height: 0;
  display: flex;
  flex-direction: column;
}
</style>
