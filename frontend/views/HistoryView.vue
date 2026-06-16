<template>
  <div class="history-view page-shell">
    <header class="page-header page-card">
      <div>
        <h2 class="page-title">会话历史</h2>
        <p class="page-desc">按 session_id 查询与管理对话记录</p>
      </div>
    </header>
    <div class="toolbar page-card">
      <el-input
        v-model="sessionId"
        placeholder="session_id"
        style="width: 280px"
        clearable
      />
      <el-button type="primary" :loading="loading" @click="fetchHistory">查询</el-button>
      <el-button type="danger" plain :loading="deleting" @click="onDelete">删除全部</el-button>
      <el-button @click="useInChat">在对话页打开</el-button>
    </div>

    <el-table
      v-loading="loading"
      class="table-card page-card"
      :data="records"
      stripe
      style="width: 100%"
    >
      <el-table-column prop="id" label="ID" width="70" />
      <el-table-column prop="create_time" label="时间" width="180">
        <template #default="{ row }">
          {{ formatTime(row.create_time) }}
        </template>
      </el-table-column>
      <el-table-column prop="user_message" label="用户消息" min-width="200" show-overflow-tooltip />
      <el-table-column label="Agent 结果" min-width="240">
        <template #default="{ row }">
          {{ summarizeAgent(row.agent_response) }}
        </template>
      </el-table-column>
      <el-table-column label="详情" width="90">
        <template #default="{ row }">
          <el-button link type="primary" @click="showDetail(row)">查看</el-button>
        </template>
      </el-table-column>
    </el-table>

    <el-dialog v-model="detailVisible" title="对话详情" width="640px">
      <p><strong>用户：</strong>{{ detailRow?.user_message }}</p>
      <WorkflowPanel v-if="detailWorkflow.length" :workflow="detailWorkflow" />
      <ResultCard v-if="detailResult && Object.keys(detailResult).length" :result="detailResult" />
      <pre v-else class="raw">{{ detailRow?.agent_response }}</pre>
    </el-dialog>
  </div>
</template>

<script setup>
import { ref } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import { getHistory, deleteHistory } from '../services/index.js'
import { getOrCreateSessionId, setSessionId } from '../src/constants.js'
import WorkflowPanel from '../components/WorkflowPanel.vue'
import ResultCard from '../components/ResultCard.vue'

const router = useRouter()
const sessionId = ref(getOrCreateSessionId())
const records = ref([])
const loading = ref(false)
const deleting = ref(false)
const detailVisible = ref(false)
const detailRow = ref(null)
const detailWorkflow = ref([])
const detailResult = ref({})

function formatTime(t) {
  if (!t) return ''
  return new Date(t).toLocaleString('zh-CN')
}

function summarizeAgent(text) {
  try {
    const p = JSON.parse(text)
    const r = p.result || {}
    if (r.task === 'prediction') return `预测 ${r.strength} MPa / ${r.elongation}%`
    if (r.task === 'design') return `设计 ${r.candidates?.length ?? 0} 组候选`
    if (r.task === 'experiment') return (r.advice || '').slice(0, 60) + '…'
    if (r.task === 'query') return `查询 samples=${r.total_samples ?? '-'}`
    return (r.summary || r.message || text).slice(0, 80)
  } catch {
    return (text || '').slice(0, 80)
  }
}

async function fetchHistory() {
  if (!sessionId.value.trim()) {
    ElMessage.warning('请输入 session_id')
    return
  }
  loading.value = true
  try {
    const data = await getHistory(sessionId.value.trim())
    records.value = data.records || []
    ElMessage.success(`共 ${records.value.length} 条`)
  } catch (e) {
    ElMessage.error(e.message)
    records.value = []
  } finally {
    loading.value = false
  }
}

async function onDelete() {
  if (!sessionId.value.trim()) return
  try {
    await ElMessageBox.confirm(`确定删除会话 ${sessionId.value} 的全部历史？`, '确认')
  } catch {
    return
  }
  deleting.value = true
  try {
    const data = await deleteHistory(sessionId.value.trim())
    ElMessage.success(`已删除 ${data.deleted_count ?? 0} 条`)
    records.value = []
  } catch (e) {
    ElMessage.error(e.message)
  } finally {
    deleting.value = false
  }
}

function showDetail(row) {
  detailRow.value = row
  detailWorkflow.value = []
  detailResult.value = {}
  try {
    const p = JSON.parse(row.agent_response)
    detailWorkflow.value = p.workflow || []
    detailResult.value = p.result || {}
  } catch {
    /* raw text */
  }
  detailVisible.value = true
}

function useInChat() {
  if (!sessionId.value.trim()) return
  setSessionId(sessionId.value.trim())
  router.push('/chat')
}
</script>

<style scoped>
.history-view {
  display: flex;
  flex-direction: column;
  gap: 16px;
  overflow-y: auto;
  height: 100%;
  padding-bottom: 24px;
}

.page-header {
  padding: 18px 22px;
}

.page-desc {
  margin: 4px 0 0;
  font-size: 13px;
  color: var(--app-text-secondary);
}

.toolbar {
  display: flex;
  gap: 8px;
  padding: 16px 20px;
  flex-wrap: wrap;
  align-items: center;
}

.table-card {
  padding: 8px;
  flex: 1;
  min-height: 200px;
}
.raw {
  white-space: pre-wrap;
  font-size: 12px;
  max-height: 300px;
  overflow: auto;
}
</style>
