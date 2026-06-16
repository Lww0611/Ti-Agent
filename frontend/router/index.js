/**
 * 路由配置（第六阶段对接各 View）
 */
import { createRouter, createWebHistory } from 'vue-router'

const routes = [
  { path: '/', redirect: '/chat' },
  {
    path: '/chat',
    name: 'Chat',
    component: () => import('../views/ChatView.vue'),
  },
  {
    path: '/dataset',
    name: 'Dataset',
    component: () => import('../views/DatasetView.vue'),
  },
  {
    path: '/history',
    name: 'History',
    component: () => import('../views/HistoryView.vue'),
  },
]

export default createRouter({
  history: createWebHistory(),
  routes,
})
