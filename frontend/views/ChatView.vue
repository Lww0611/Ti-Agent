<template>
  <div class="chat-view page-shell">
    <header class="chat-header page-card">
      <div class="header-row">
        <div>
          <h1 class="page-title">Agent 对话</h1>
          <p class="page-desc">材料预测、逆向设计与数据库查询</p>
        </div>
        <div class="session-tools">
          <span class="label">会话</span>
          <el-input
            v-model="sessionId"
            class="session-input"
            size="default"
            placeholder="session_id"
          />
          <el-button size="default" plain @click="copySession">复制</el-button>
          <el-button size="default" plain @click="confirmNewSession">新会话</el-button>
          <el-button size="default" plain @click="loadHistory">历史</el-button>
        </div>
      </div>
      <div class="quick-prompts">
        <el-button
          v-for="p in quickPrompts"
          :key="p.text"
          size="small"
          round
          class="prompt-chip"
          :disabled="loading"
          @click="onSend(p.text)"
        >
          {{ p.label }}
        </el-button>
      </div>
    </header>

    <div class="chat-layout">
      <section class="chat-pane page-card">
        <ChatWindow :messages="messages" :loading="loading" @send="onSend" />
      </section>
      <aside class="result-pane page-card">
        <div class="result-pane-header">工作流与结果</div>
        <div class="result-scroll">
          <WorkflowPanel :workflow="workflow" />
          <ResultCard :result="result" />
          <div v-if="!workflow.length && !hasResult" class="result-placeholder">
            发送消息后，工作流与结构化结果将显示在此处
          </div>
        </div>
      </aside>
    </div>
  </div>
</template>

<script setup>
import { computed, onMounted, ref } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import ChatWindow from '../components/ChatWindow.vue'
import WorkflowPanel from '../components/WorkflowPanel.vue'
import ResultCard from '../components/ResultCard.vue'
import { postChat, getHistory } from '../services/index.js'
import { getOrCreateSessionId, setSessionId } from '../src/constants.js'

const sessionId = ref('')
const messages = ref([])
const workflow = ref([])
const result = ref({})
const loading = ref(false)

const hasResult = computed(
  () => result.value && Object.keys(result.value).length > 0,
)

const quickPrompts = [
  { label: '数据库概览', text: '材料数据库里有多少样本？强度范围是多少？' },
  { label: '强度分布', text: '查询数据库的抗拉强度分布统计' },
  { label: '预测示例', text: '预测 Ti-6Al-4V 在固溶 950°C 水淬、时效 540°C 空冷后的强度和延伸率' },
  {
    label: '逆向设计',
    text: '帮我逆向设计目标强度 1100 MPa、延伸率 10% 的钛合金成分',
  },
]

onMounted(() => {
  sessionId.value = getOrCreateSessionId()
})

async function copySession() {
  if (!sessionId.value.trim()) return
  try {
    await navigator.clipboard.writeText(sessionId.value.trim())
    ElMessage.success('已复制 session_id')
  } catch {
    ElMessage.warning('复制失败，请手动选择复制')
  }
}

async function confirmNewSession() {
  if (messages.value.length > 0) {
    try {
      await ElMessageBox.confirm('将清空当前对话，是否继续？', '新会话')
    } catch {
      return
    }
  }
  newSession()
}

function newSession() {
  sessionId.value = `web-${Date.now().toString(36)}`
  setSessionId(sessionId.value)
  messages.value = []
  workflow.value = []
  result.value = {}
}

function summarizeResult(res) {
  const t = res?.task
  if (t === 'prediction') {
    return `预测：强度 ${res.strength} MPa，延伸率 ${res.elongation}%`
  }
  if (t === 'design') {
    const n = res.candidates?.length ?? 0
    return `逆向设计：${n} 组候选，推荐 rank=${res.recommended_candidate?.rank ?? '-'}`
  }
  if (t === 'query') {
    if (res.total_samples != null) {
      return `数据查询：共 ${res.total_samples} 条样本，强度 ${res.strength_min}–${res.strength_max} MPa`
    }
    if (res.items?.length) return `数据查询：返回 ${res.items.length} 条样本`
    return `数据查询：${res.summary || '统计完成'}`
  }
  if (t === 'experiment') {
    return (res.advice || res.summary || '实验建议已生成').slice(0, 200)
  }
  return res.summary || res.message || JSON.stringify(res).slice(0, 300)
}

async function onSend(text) {
  if (!sessionId.value.trim()) {
    ElMessage.warning('请填写 session_id')
    return
  }
  setSessionId(sessionId.value.trim())
  messages.value.push({ role: 'user', content: text })
  loading.value = true
  workflow.value = []
  result.value = {}
  try {
    const data = await postChat(sessionId.value.trim(), text)
    workflow.value = data.workflow || []
    result.value = data.result || {}
    messages.value.push({
      role: 'assistant',
      content: summarizeResult(data.result),
    })
  } catch (e) {
    ElMessage.error(e.message)
    messages.value.push({ role: 'assistant', content: `错误：${e.message}` })
  } finally {
    loading.value = false
  }
}

async function loadHistory() {
  if (!sessionId.value.trim()) return
  try {
    const data = await getHistory(sessionId.value.trim())
    messages.value = []
    for (const rec of data.records || []) {
      messages.value.push({ role: 'user', content: rec.user_message })
      let summary = rec.agent_response
      try {
        const parsed = JSON.parse(rec.agent_response)
        workflow.value = parsed.workflow || []
        result.value = parsed.result || {}
        summary = summarizeResult(parsed.result)
      } catch {
        /* 纯文本历史 */
      }
      messages.value.push({ role: 'assistant', content: summary })
    }
    ElMessage.success(`已加载 ${data.records?.length ?? 0} 条历史`)
  } catch (e) {
    ElMessage.error(e.message)
  }
}
</script>

<style scoped>
.chat-view {
  display: flex;
  flex-direction: column;
  gap: 16px;
  height: 100%;
  min-height: 0;
}

.chat-header {
  flex-shrink: 0;
  padding: 18px 22px;
}

.header-row {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: 16px;
  margin-bottom: 14px;
}

.page-desc {
  margin: 4px 0 0;
  font-size: 13px;
  color: var(--app-text-secondary);
}

.session-tools {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.session-input {
  width: 200px;
}

.label {
  font-size: 12px;
  color: var(--app-text-secondary);
  font-weight: 500;
}

.quick-prompts {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.prompt-chip {
  border-color: var(--app-border);
  color: var(--app-text-secondary);
}

.prompt-chip:hover {
  color: var(--app-accent);
  border-color: var(--app-accent);
}

/* 双栏等高，右侧内部滚动，不撑出视口 */
.chat-layout {
  flex: 1;
  min-height: 0;
  display: grid;
  grid-template-columns: 1fr minmax(300px, 36%);
  gap: 16px;
  align-items: stretch;
}

.chat-pane,
.result-pane {
  min-height: 0;
  display: flex;
  flex-direction: column;
  padding: 0;
  overflow: hidden;
}

.chat-pane {
  padding: 16px;
}

.result-pane-header {
  flex-shrink: 0;
  padding: 14px 18px;
  font-size: 13px;
  font-weight: 600;
  color: var(--app-text-secondary);
  letter-spacing: 0.02em;
  border-bottom: 1px solid var(--app-border);
}

.result-scroll {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  padding: 12px 16px 16px;
}

.result-placeholder {
  font-size: 13px;
  color: var(--app-text-secondary);
  text-align: center;
  padding: 32px 16px;
  line-height: 1.6;
}

@media (max-width: 992px) {
  .chat-layout {
    grid-template-columns: 1fr;
    grid-template-rows: 1fr auto;
  }

  .result-pane {
    max-height: 42vh;
  }
}
</style>
