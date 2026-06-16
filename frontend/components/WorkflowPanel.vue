<template>
  <div v-if="workflow?.length" class="workflow-panel">
    <div class="panel-label">工作流</div>
    <el-steps
      :active="workflow.length"
      direction="vertical"
      finish-status="success"
      class="compact-steps"
    >
      <el-step v-for="(step, i) in workflow" :key="i" :title="step" />
    </el-steps>
  </div>
</template>

<script setup>
defineProps({
  workflow: { type: Array, default: () => [] },
})
</script>

<style scoped>
.workflow-panel {
  margin-bottom: 14px;
  padding-bottom: 14px;
  border-bottom: 1px solid var(--app-border);
}

.panel-label {
  font-size: 12px;
  font-weight: 600;
  color: var(--app-text-secondary);
  text-transform: uppercase;
  letter-spacing: 0.05em;
  margin-bottom: 10px;
}

.compact-steps :deep(.el-step__title) {
  font-size: 13px;
  line-height: 1.4;
}

.compact-steps :deep(.el-step__head) {
  width: 20px;
}
</style>
