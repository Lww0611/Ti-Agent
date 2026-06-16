<template>
  <div class="dataset-view page-shell" v-loading="loading">
    <div class="page-header page-card">
      <div>
        <h2 class="page-title">材料数据库可视化</h2>
        <p class="page-desc">样本统计与分布图表</p>
      </div>
      <el-button type="primary" plain :loading="loading" @click="loadAll">刷新</el-button>
    </div>

    <el-alert
      v-if="!loading && overview.total_samples === 0"
      type="warning"
      :closable="false"
      show-icon
      title="数据库暂无样本"
      description="请在项目根目录执行：cd titanium-agent && python scripts/import_dataset.py --csv ../newdata3.csv"
      class="empty-alert"
    />

    <template v-else-if="!loadError">
      <el-row :gutter="16" class="overview-row">
        <el-col :xs="12" :sm="6">
          <el-statistic title="样本总数" :value="overview.total_samples ?? 0" />
        </el-col>
        <el-col :xs="12" :sm="6">
          <el-statistic title="强度最小 (MPa)" :value="overview.strength_min ?? '-'" />
        </el-col>
        <el-col :xs="12" :sm="6">
          <el-statistic title="强度最大 (MPa)" :value="overview.strength_max ?? '-'" />
        </el-col>
        <el-col :xs="12" :sm="6">
          <el-statistic
            title="延伸率均值"
            :value="overview.elongation_avg ?? '-'"
            suffix="%"
          />
        </el-col>
      </el-row>

      <el-row :gutter="16">
        <el-col :xs="24" :md="12">
          <el-card shadow="never" v-loading="chartLoading">
            <template #header>抗拉强度分布</template>
            <div ref="strengthChartRef" class="chart" />
          </el-card>
        </el-col>
        <el-col :xs="24" :md="12">
          <el-card shadow="never" v-loading="chartLoading">
            <template #header>延伸率分布</template>
            <div ref="elongChartRef" class="chart" />
          </el-card>
        </el-col>
      </el-row>

      <el-row :gutter="16" class="second-row">
        <el-col :xs="24" :md="12">
          <el-card shadow="never" v-loading="chartLoading">
            <template #header>转变温度分布</template>
            <div ref="tempChartRef" class="chart" />
          </el-card>
        </el-col>
        <el-col :xs="24" :md="12">
          <el-card shadow="never" v-loading="chartLoading">
            <template #header>工艺类型统计</template>
            <div ref="processChartRef" class="chart" />
          </el-card>
        </el-col>
      </el-row>

      <el-card shadow="never" class="element-card" v-loading="elementLoading">
        <template #header>
          <div class="element-header">
            <span>元素含量分布</span>
            <el-select
              v-model="selectedElement"
              size="small"
              style="width: 140px"
              clearable
              placeholder="默认四元素"
              @change="loadElements"
            >
              <el-option label="默认四元素" value="" />
              <el-option v-for="el in ELEMENT_COLUMNS" :key="el" :label="el" :value="el" />
            </el-select>
          </div>
        </template>
        <div ref="elementChartRef" class="chart chart-wide" />
      </el-card>

      <el-card shadow="never" class="samples-card">
        <template #header>样本列表</template>
        <el-table :data="samples" stripe size="small" max-height="400">
          <el-table-column prop="id" label="ID" width="70" />
          <el-table-column prop="strength" label="强度 (MPa)" width="100" />
          <el-table-column prop="elongation" label="延伸率 (%)" width="100" />
          <el-table-column prop="source" label="来源" min-width="160" show-overflow-tooltip />
          <el-table-column prop="process" label="工艺" min-width="200" show-overflow-tooltip />
        </el-table>
        <div class="pager">
          <el-pagination
            v-model:current-page="samplePage"
            :page-size="samplePageSize"
            :total="sampleTotal"
            layout="total, prev, pager, next"
            small
            @current-change="loadSamples"
          />
        </div>
      </el-card>
    </template>

    <el-alert v-else type="error" :title="loadError" :closable="false" show-icon />
  </div>
</template>

<script setup>
import { nextTick, onMounted, onUnmounted, ref } from 'vue'
import { ElMessage } from 'element-plus'
import { ELEMENT_COLUMNS } from '../src/constants.js'
import {
  getDatasetOverview,
  getStrengthDistribution,
  getElongationDistribution,
  getElementDistribution,
  getDatasetSamples,
  getProcessSummary,
  getTransitionTemperatureDistribution,
} from '../services/index.js'

let echartsModule = null

async function getEcharts() {
  if (!echartsModule) {
    echartsModule = await import('echarts')
  }
  return echartsModule
}

const loading = ref(false)
const chartLoading = ref(false)
const elementLoading = ref(false)
const loadError = ref('')
const overview = ref({})

const selectedElement = ref('')
const strengthChartRef = ref(null)
const elongChartRef = ref(null)
const tempChartRef = ref(null)
const processChartRef = ref(null)
const elementChartRef = ref(null)

let strengthChart = null
let elongChart = null
let tempChart = null
let processChart = null
let elementChart = null

const samples = ref([])
const samplePage = ref(1)
const samplePageSize = 20
const sampleTotal = ref(0)

function renderBar(echarts, chart, dom, bins) {
  if (!dom) return chart
  if (!chart) chart = echarts.init(dom)
  chart.setOption({
    tooltip: { trigger: 'axis' },
    xAxis: {
      type: 'category',
      data: bins.map((b) => b.range),
      axisLabel: { rotate: 30 },
    },
    yAxis: { type: 'value', name: '样本数' },
    series: [
      {
        type: 'bar',
        data: bins.map((b) => b.count),
        itemStyle: { color: '#409eff' },
      },
    ],
    grid: { left: 48, right: 16, bottom: 64, top: 24 },
  })
  return chart
}

function renderCompareElements(echarts, dom, items) {
  if (!dom) return null
  const chart = elementChart || echarts.init(dom)
  const names = items.map((e) => e.name)
  chart.setOption({
    tooltip: { trigger: 'axis' },
    legend: { data: ['平均含量', '最小', '最大'] },
    xAxis: { type: 'category', data: names },
    yAxis: { type: 'value', name: 'wt%' },
    series: [
      { name: '平均含量', type: 'bar', data: items.map((e) => e.avg ?? 0) },
      { name: '最小', type: 'line', data: items.map((e) => e.min ?? 0) },
      { name: '最大', type: 'line', data: items.map((e) => e.max ?? 0) },
    ],
    grid: { left: 48, right: 16, bottom: 40, top: 48 },
  })
  return chart
}

function renderElementBins(echarts, dom, item) {
  if (!dom || !item) return null
  const chart = elementChart || echarts.init(dom)
  const bins = item.bins || []
  chart.setOption({
    title: { text: `${item.name} 含量分布`, left: 'center', textStyle: { fontSize: 14 } },
    tooltip: { trigger: 'axis' },
    xAxis: {
      type: 'category',
      data: bins.map((b) => b.range),
      axisLabel: { rotate: 30 },
    },
    yAxis: { type: 'value', name: '样本数' },
    series: [
      {
        type: 'bar',
        data: bins.map((b) => b.count),
        itemStyle: { color: '#67c23a' },
      },
    ],
    grid: { left: 48, right: 16, bottom: 64, top: 40 },
  })
  return chart
}

function renderProcessPie(echarts, dom, items) {
  if (!dom) return null
  const chart = processChart || echarts.init(dom)
  chart.setOption({
    tooltip: { trigger: 'item' },
    series: [
      {
        type: 'pie',
        radius: '60%',
        data: items.map((i) => ({ name: i.name, value: i.count })),
      },
    ],
  })
  return chart
}

async function loadElements() {
  elementLoading.value = true
  try {
    const echarts = await getEcharts()
    const data = await getElementDistribution(selectedElement.value || undefined)
    const items = data.elements || []
    await nextTick()
    if (selectedElement.value && items.length === 1) {
      elementChart = renderElementBins(echarts, elementChartRef.value, items[0])
    } else {
      elementChart = renderCompareElements(echarts, elementChartRef.value, items)
    }
  } catch (e) {
    ElMessage.error(e.message)
  } finally {
    elementLoading.value = false
  }
}

async function loadSamples() {
  try {
    const data = await getDatasetSamples({
      page: samplePage.value,
      page_size: samplePageSize,
      sort: 'strength_desc',
    })
    samples.value = data.items || []
    sampleTotal.value = data.total ?? 0
  } catch (e) {
    ElMessage.error(e.message)
  }
}

async function loadAll() {
  loading.value = true
  chartLoading.value = true
  loadError.value = ''
  try {
    const echarts = await getEcharts()
    const [ov, strength, elong, temp, process] = await Promise.all([
      getDatasetOverview(),
      getStrengthDistribution(),
      getElongationDistribution(),
      getTransitionTemperatureDistribution(),
      getProcessSummary(),
    ])
    overview.value = ov
    await nextTick()
    strengthChart = renderBar(
      echarts,
      strengthChart,
      strengthChartRef.value,
      strength.bins || [],
    )
    elongChart = renderBar(echarts, elongChart, elongChartRef.value, elong.bins || [])
    tempChart = renderBar(echarts, tempChart, tempChartRef.value, temp.bins || [])
    processChart = renderProcessPie(
      echarts,
      processChartRef.value,
      process.items || [],
    )
    if ((ov.total_samples ?? 0) > 0) {
      await loadElements()
      await loadSamples()
    }
  } catch (e) {
    loadError.value = e.message
    ElMessage.error(e.message)
  } finally {
    loading.value = false
    chartLoading.value = false
  }
}

function onResize() {
  strengthChart?.resize()
  elongChart?.resize()
  tempChart?.resize()
  processChart?.resize()
  elementChart?.resize()
}

onMounted(() => {
  loadAll()
  window.addEventListener('resize', onResize)
})

onUnmounted(() => {
  window.removeEventListener('resize', onResize)
  strengthChart?.dispose()
  elongChart?.dispose()
  tempChart?.dispose()
  processChart?.dispose()
  elementChart?.dispose()
})
</script>

<style scoped>
.dataset-view {
  display: flex;
  flex-direction: column;
  gap: 16px;
  overflow-y: auto;
  height: 100%;
  padding-bottom: 24px;
}

.page-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 18px 22px;
}

.page-desc {
  margin: 4px 0 0;
  font-size: 13px;
  color: var(--app-text-secondary);
}

.overview-row {
  margin-bottom: 0;
}

.second-row {
  margin-top: 0;
}

.element-card,
.samples-card {
  border-radius: var(--app-radius);
  border: 1px solid var(--app-border);
  box-shadow: var(--app-shadow);
}
.chart {
  height: 320px;
}
.chart-wide {
  height: 360px;
}
.element-card,
.samples-card {
  margin-top: 16px;
}
.element-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}
.empty-alert {
  margin-bottom: 16px;
}
.pager {
  margin-top: 12px;
  display: flex;
  justify-content: flex-end;
}
</style>
