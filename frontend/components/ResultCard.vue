<template>
  <div v-if="hasContent" class="result-card">
    <div class="panel-label">{{ title }}</div>
    <div class="result-body">
      <!-- 性能预测 -->
      <template v-if="result.task === 'prediction'">
        <el-descriptions :column="1" border size="small" class="desc-block">
          <el-descriptions-item label="抗拉强度">
            {{ result.strength }} MPa
          </el-descriptions-item>
          <el-descriptions-item label="延伸率">
            {{ result.elongation }} %
          </el-descriptions-item>
        </el-descriptions>
        <p v-if="result.summary" class="summary">{{ result.summary }}</p>
      </template>

      <!-- 逆向设计 -->
      <template v-else-if="result.task === 'design'">
        <el-alert
          v-if="recommended"
          type="success"
          :closable="false"
          show-icon
          class="rec-alert"
          :title="`推荐 rank ${recommended.rank} · 误差 ${recommended.total_error}`"
        />
        <div class="table-wrap">
          <el-table :data="result.candidates || []" stripe size="small">
            <el-table-column prop="rank" label="#" width="44" />
            <el-table-column prop="predicted_strength" label="强度" width="72" />
            <el-table-column prop="predicted_elongation" label="延伸" width="64" />
            <el-table-column prop="total_error" label="误差" width="64" />
            <el-table-column label="成分" width="64">
              <template #default="{ row }">
                <el-button link type="primary" size="small" @click="openComposition(row)">
                  查看
                </el-button>
              </template>
            </el-table-column>
          </el-table>
        </div>
      </template>

      <!-- 数据查询 -->
      <template v-else-if="result.task === 'query'">
        <template v-if="isOverviewQuery">
          <el-descriptions :column="1" border size="small" class="desc-block">
            <el-descriptions-item label="样本总数">
              {{ result.total_samples }}
            </el-descriptions-item>
            <el-descriptions-item label="强度范围">
              {{ result.strength_min }} – {{ result.strength_max }} MPa
            </el-descriptions-item>
            <el-descriptions-item label="强度均值">
              {{ result.strength_avg }} MPa
            </el-descriptions-item>
            <el-descriptions-item label="延伸率均值">
              {{ result.elongation_avg }} %
            </el-descriptions-item>
          </el-descriptions>
        </template>
        <div v-else-if="result.items?.length" class="table-wrap">
          <el-table :data="result.items" stripe size="small">
            <el-table-column prop="id" label="ID" width="52" />
            <el-table-column prop="strength" label="强度" width="64" />
            <el-table-column prop="elongation" label="延伸" width="56" />
            <el-table-column prop="source" label="来源" min-width="80" show-overflow-tooltip />
          </el-table>
        </div>
        <div v-else-if="result.bins?.length" class="table-wrap">
          <el-table :data="result.bins.slice(0, 8)" stripe size="small">
            <el-table-column prop="range" label="区间" />
            <el-table-column prop="count" label="数" width="56" />
          </el-table>
        </div>
        <div v-else-if="result.elements?.length" class="table-wrap">
          <el-table :data="result.elements" stripe size="small">
            <el-table-column prop="name" label="元素" width="56" />
            <el-table-column prop="avg" label="均" width="56" />
            <el-table-column prop="min" label="min" width="52" />
            <el-table-column prop="max" label="max" width="52" />
          </el-table>
        </div>
        <pre v-else class="json-block">{{ formatJson(result) }}</pre>
      </template>

      <template v-else-if="result.task === 'experiment'">
        <div class="advice" v-html="formatAdvice(result.advice)" />
      </template>

      <template v-else-if="result.task === 'chat'">
        <p class="summary">{{ result.message }}</p>
      </template>

      <pre v-else class="json-block">{{ formatJson(result) }}</pre>
    </div>
  </div>

  <el-dialog v-model="compDialogVisible" title="候选成分 (wt%)" width="720px" align-center>
    <el-table v-if="activeComposition" :data="compositionRows" size="small" max-height="400">
      <el-table-column prop="element" label="元素" width="80" />
      <el-table-column prop="value" label="含量" width="100" />
      <el-table-column prop="source" label="来源" width="100">
        <template #default="{ row }">
          <el-tag :type="row.source === 'CVAE' ? 'primary' : 'info'" size="small">
            {{ row.source }}
          </el-tag>
        </template>
      </el-table-column>
    </el-table>
  </el-dialog>
</template>

<script setup>
import { computed, ref } from 'vue'
import { CVAE_ELEMENTS, PLATFORM_EXTRA_ELEMENTS } from '../src/constants.js'

const props = defineProps({
  result: { type: Object, default: () => ({}) },
})

const compDialogVisible = ref(false)
const activeComposition = ref(null)

const hasContent = computed(() => props.result && Object.keys(props.result).length > 0)

const title = computed(() => {
  const t = props.result?.task
  const map = {
    prediction: '性能预测',
    design: '逆向设计',
    query: '数据查询',
    experiment: '实验建议',
    chat: '回复',
  }
  return map[t] || '结果'
})

const recommended = computed(() => props.result?.recommended_candidate)

const isOverviewQuery = computed(
  () => props.result?.task === 'query' && props.result?.total_samples != null,
)

const compositionRows = computed(() => {
  const comp = activeComposition.value
  if (!comp) return []
  return [...CVAE_ELEMENTS, ...PLATFORM_EXTRA_ELEMENTS].map((el) => ({
    element: el,
    value: comp[el] ?? 0,
    source: CVAE_ELEMENTS.includes(el) ? 'CVAE' : '补零',
  }))
})

function formatJson(obj) {
  const { summary, ...rest } = obj || {}
  const data = summary ? { ...rest, summary } : obj
  return JSON.stringify(data, null, 2)
}

function formatAdvice(text) {
  if (!text) return ''
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/\n/g, '<br/>')
}

function openComposition(row) {
  activeComposition.value = row.composition
  compDialogVisible.value = true
}
</script>

<style scoped>
.result-card {
  margin-bottom: 0;
}

.panel-label {
  font-size: 12px;
  font-weight: 600;
  color: var(--app-text-secondary);
  text-transform: uppercase;
  letter-spacing: 0.05em;
  margin-bottom: 10px;
}

.result-body {
  font-size: 13px;
}

.desc-block {
  width: 100%;
}

.table-wrap {
  overflow-x: auto;
  border-radius: var(--app-radius-sm);
  border: 1px solid var(--app-border);
}

.table-wrap :deep(.el-table) {
  font-size: 12px;
}

.summary,
.advice {
  margin-top: 10px;
  line-height: 1.65;
  color: var(--app-text);
}

.json-block {
  margin: 0;
  font-size: 11px;
  overflow: auto;
  max-height: 200px;
  padding: 10px;
  background: #f8f9fb;
  border-radius: var(--app-radius-sm);
  border: 1px solid var(--app-border);
}

.rec-alert {
  margin-bottom: 10px;
}

.rec-alert :deep(.el-alert__title) {
  font-size: 13px;
}
</style>
