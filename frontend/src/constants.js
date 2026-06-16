/** 数据库 22 元素列（与 backend database/models.py ELEMENT_COLUMNS 一致） */
export const ELEMENT_COLUMNS = [
  'Ti', 'Mo', 'Al', 'Sn', 'V', 'Zr', 'Cr', 'Nb', 'Ta', 'Fe',
  'W', 'Si', 'O', 'C', 'N', 'H', 'Ni', 'Cu', 'B', 'Mn', 'Y', 'Zn',
]

/** CVAE 14 元素（与后端 services/constants.py 一致） */
export const CVAE_ELEMENTS = [
  'Ti', 'Al', 'Sn', 'V', 'Zr', 'Mo', 'Cr', 'Nb', 'Ta', 'Fe', 'Si', 'O', 'C', 'N',
]

/** 平台补零 8 元素 */
export const PLATFORM_EXTRA_ELEMENTS = [
  'W', 'H', 'Ni', 'Cu', 'B', 'Mn', 'Y', 'Zn',
]

export const ALL_ELEMENTS = [...CVAE_ELEMENTS, ...PLATFORM_EXTRA_ELEMENTS]

export const SESSION_STORAGE_KEY = 'titanium_session_id'

export function getOrCreateSessionId() {
  let id = localStorage.getItem(SESSION_STORAGE_KEY)
  if (!id) {
    id = `web-${Date.now().toString(36)}`
    localStorage.setItem(SESSION_STORAGE_KEY, id)
  }
  return id
}

export function setSessionId(id) {
  localStorage.setItem(SESSION_STORAGE_KEY, id)
}
