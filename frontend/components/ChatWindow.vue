<template>
  <div class="chat-window">
    <div ref="listRef" class="message-list">
      <div
        v-for="(msg, i) in messages"
        :key="i"
        :class="['message-row', msg.role]"
      >
        <div class="bubble">
          <div class="role-label">{{ msg.role === 'user' ? '你' : 'Agent' }}</div>
          <div class="content">{{ msg.content }}</div>
        </div>
      </div>
      <div v-if="loading" class="message-row assistant">
        <div class="bubble loading-bubble">
          <el-icon class="is-loading"><Loading /></el-icon>
          <span>思考中…</span>
        </div>
      </div>
      <div v-if="!messages.length && !loading" class="empty-hint">
        输入材料成分、工艺或设计目标，点击发送开始对话
      </div>
    </div>
    <div class="input-bar">
      <el-input
        v-model="input"
        type="textarea"
        :rows="3"
        resize="none"
        placeholder="输入问题…（Enter 换行，请点击发送按钮提交）"
        :disabled="loading"
      />
      <el-button
        type="primary"
        class="send-btn"
        :loading="loading"
        @click="send"
      >
        发送
      </el-button>
    </div>
  </div>
</template>

<script setup>
import { nextTick, ref, watch } from 'vue'
import { Loading } from '@element-plus/icons-vue'

const props = defineProps({
  messages: { type: Array, default: () => [] },
  loading: { type: Boolean, default: false },
})

const emit = defineEmits(['send'])

const input = ref('')
const listRef = ref(null)

watch(
  () => [props.messages.length, props.loading],
  () => {
    nextTick(() => {
      if (listRef.value) {
        listRef.value.scrollTop = listRef.value.scrollHeight
      }
    })
  },
)

function send() {
  const text = input.value.trim()
  if (!text || props.loading) return
  emit('send', text)
  input.value = ''
}
</script>

<style scoped>
.chat-window {
  display: flex;
  flex-direction: column;
  height: 100%;
  min-height: 0;
}

.message-list {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  padding: 4px 2px 12px;
  scroll-behavior: smooth;
}

.message-row {
  display: flex;
  margin-bottom: 14px;
}

.message-row.user {
  justify-content: flex-end;
}

.message-row.assistant {
  justify-content: flex-start;
}

.bubble {
  max-width: 88%;
  padding: 12px 16px;
  border-radius: 14px;
  font-size: 14px;
  line-height: 1.55;
}

.message-row.user .bubble {
  background: var(--chat-user-bg);
  color: var(--chat-user-text);
  border-bottom-right-radius: 4px;
  box-shadow: 0 2px 8px rgba(99, 102, 241, 0.25);
}

.message-row.user .role-label {
  color: rgba(255, 255, 255, 0.75);
}

.message-row.assistant .bubble {
  background: var(--chat-assistant-bg);
  border: 1px solid var(--app-border);
  border-bottom-left-radius: 4px;
  box-shadow: var(--app-shadow);
}

.role-label {
  font-size: 11px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--app-text-secondary);
  margin-bottom: 6px;
}

.content {
  white-space: pre-wrap;
  word-break: break-word;
}

.input-bar {
  flex-shrink: 0;
  display: flex;
  gap: 10px;
  align-items: flex-end;
  padding-top: 12px;
  border-top: 1px solid var(--app-border);
}

.input-bar :deep(.el-textarea__inner) {
  border-radius: var(--app-radius-sm);
  padding: 10px 12px;
  font-size: 14px;
  box-shadow: none;
}

.input-bar :deep(.el-textarea__inner:focus) {
  border-color: var(--app-accent);
}

.send-btn {
  flex-shrink: 0;
  min-width: 88px;
  height: 40px;
  border-radius: var(--app-radius-sm);
  font-weight: 500;
}

.loading-bubble {
  display: flex;
  align-items: center;
  gap: 8px;
  color: var(--app-text-secondary);
}

.empty-hint {
  text-align: center;
  color: var(--app-text-secondary);
  font-size: 13px;
  padding: 48px 20px;
  line-height: 1.6;
}
</style>
