import { defineStore } from 'pinia'
import { ref, computed } from 'vue'

export interface MCScenario {
  id: string
  name: string
  description: string
  params: Record<string, number>
  category: string
}

export interface MCResult {
  scenario: string
  iterations: number
  estimate: number
  trueValue?: number
  error?: number
  samples: number[]
  convergence: number[]
}

export interface HypTestResult {
  testType: string
  statistic: number
  pValue: number
  significant: boolean
  alpha: number
  df?: number
  interpretation: string
  conclusion: string
  warnings: string[]
  effectSize?: number
  ci?: [number, number]
  groupStats?: {
    n1: number; mean1: number; sd1: number
    n2: number; mean2: number; sd2: number
  }
}

function normalRandom(): number {
  let u = 0, v = 0
  while (u === 0) u = Math.random()
  while (v === 0) v = Math.random()
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v)
}

function runMC(scenario: MCScenario, n: number): MCResult {
  const samples: number[] = []
  const convergence: number[] = []

  if (scenario.id === 'pi') {
    let inside = 0
    for (let i = 0; i < n; i++) {
      const x = Math.random() * 2 - 1, y = Math.random() * 2 - 1
      if (x * x + y * y <= 1) inside++
      samples.push(x * x + y * y <= 1 ? 1 : 0)
      convergence.push((inside / (i + 1)) * 4)
    }
    const estimate = (inside / n) * 4
    return { scenario: 'pi', iterations: n, estimate, trueValue: Math.PI, error: Math.abs(estimate - Math.PI), samples, convergence }
  }
  if (scenario.id === 'brownian') {
    let pos = 0
    const dt = scenario.params.dt || 0.01
    for (let i = 0; i < n; i++) { pos += normalRandom() * Math.sqrt(dt); samples.push(pos) }
    convergence.push(...samples.slice(0, 200))
    return { scenario: 'brownian', iterations: n, estimate: pos, samples, convergence }
  }
  if (scenario.id === 'option') {
    const { S0 = 100, K = 105, r = 0.05, sigma = 0.2, T = 1 } = scenario.params
    let payoffSum = 0
    for (let i = 0; i < n; i++) {
      const ST = S0 * Math.exp((r - 0.5 * sigma * sigma) * T + sigma * Math.sqrt(T) * normalRandom())
      const p = Math.max(ST - K, 0); payoffSum += p; samples.push(p)
      if ((i + 1) % 50 === 0) convergence.push((payoffSum / (i + 1)) * Math.exp(-r * T))
    }
    return { scenario: 'option', iterations: n, estimate: (payoffSum / n) * Math.exp(-r * T), samples, convergence }
  }
  if (scenario.id === 'random_walk') {
    let pos = 0
    for (let i = 0; i < n; i++) { pos += Math.random() > 0.5 ? 1 : -1; samples.push(pos) }
    convergence.push(...samples.slice(0, 200))
    return { scenario: 'random_walk', iterations: n, estimate: pos, samples, convergence }
  }
  if (scenario.id === 'diffusion') {
    const { D = 1, dt = 0.01 } = scenario.params
    let x = 0, y = 0
    for (let i = 0; i < n; i++) {
      x += normalRandom() * Math.sqrt(2 * D * dt); y += normalRandom() * Math.sqrt(2 * D * dt)
      samples.push(Math.sqrt(x * x + y * y))
    }
    convergence.push(...samples.slice(0, 200))
    return { scenario: 'diffusion', iterations: n, estimate: Math.sqrt(x * x + y * y), samples, convergence }
  }
  // gambler
  const { p = 0.45, bankroll = 50, goal = 100 } = scenario.params
  let ruinCount = 0
  for (let i = 0; i < n; i++) {
    let money = bankroll
    let steps = 0
    while (money > 0 && money < goal && steps < 10000) { money += Math.random() < p ? 1 : -1; steps++ }
    if (money <= 0) ruinCount++
    samples.push(money <= 0 ? 0 : 1)
    convergence.push(ruinCount / (i + 1))
  }
  return { scenario: 'gambler', iterations: n, estimate: ruinCount / n, samples, convergence }
}

export const SCENARIOS: MCScenario[] = [
  { id: 'pi', name: '圆周率π估算', description: '随机投点估算π值，观察收敛过程', params: {}, category: '基础' },
  { id: 'brownian', name: '布朗运动模拟', description: '粒子热运动随机路径模拟', params: { dt: 0.01 }, category: '物理' },
  { id: 'option', name: '欧式期权定价', description: 'Black-Scholes期权价格蒙特卡洛估算', params: { S0: 100, K: 105, r: 0.05, sigma: 0.2, T: 1 }, category: '金融' },
  { id: 'random_walk', name: '随机游走', description: '一维离散随机游走轨迹模拟', params: {}, category: '基础' },
  { id: 'diffusion', name: '粒子扩散', description: '二维粒子随机扩散位移分析', params: { D: 1, dt: 0.01 }, category: '物理' },
  { id: 'gambler', name: '赌徒破产', description: '不利赌局下资金耗尽概率估算', params: { p: 0.45, bankroll: 50, goal: 100 }, category: '概率' }
]

export const useMCStore = defineStore('mc', () => {
  const currentScenario = ref<MCScenario>(SCENARIOS[0])
  const iterations = ref(1000)
  const result = ref<MCResult | null>(null)
  const testResult = ref<HypTestResult | null>(null)
  const isRunning = ref(false)

  function runSimulation() {
    isRunning.value = true
    setTimeout(() => { result.value = runMC(currentScenario.value, iterations.value); isRunning.value = false }, 10)
  }

  function runTest(g1: number[], g2: number[]) {
    const n1 = g1.length, n2 = g2.length
    const m1 = g1.reduce((a, b) => a + b, 0) / n1
    const m2 = g2.reduce((a, b) => a + b, 0) / n2
    const v1 = g1.reduce((s, x) => s + (x - m1) ** 2, 0) / (n1 - 1)
    const v2 = g2.reduce((s, x) => s + (x - m2) ** 2, 0) / (n2 - 1)
    const sd1 = Math.sqrt(v1), sd2 = Math.sqrt(v2)
    const se = Math.sqrt(v1 / n1 + v2 / n2)
    const t = (m1 - m2) / se
    const df = Math.round((v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1)))
    const pValue = 2 * (1 - Math.min(0.9999, Math.abs(t) / (Math.abs(t) + Math.sqrt(df))))
    const pooledSd = Math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    const effectSize = Math.abs(m1 - m2) / pooledSd
    const ciLow = (m1 - m2) - 1.96 * se
    const ciHigh = (m1 - m2) + 1.96 * se

    const warnings: string[] = []
    if (n1 < 30 || n2 < 30) warnings.push('样本量较小(n<30)，建议核对正态性假设是否成立，可考虑非参数检验(Mann-Whitney U)')
    if (Math.max(v1, v2) / Math.min(v1, v2) > 4) warnings.push('两组方差差异较大(方差比>4)，Welch已校正自由度，但效应量(Cohen\'s d)解读需谨慎')

    let interpretation: string
    if (pValue < 0.001) {
      interpretation = `p = ${pValue.toFixed(4)}，远小于显著性水平 α = 0.05，观测到的组间差异极难用随机误差解释`
    } else if (pValue < 0.01) {
      interpretation = `p = ${pValue.toFixed(4)}，小于显著性水平 α = 0.01，组间差异具有较高统计学意义`
    } else if (pValue < 0.05) {
      interpretation = `p = ${pValue.toFixed(4)}，小于显著性水平 α = 0.05，在 5% 水平下具有统计学意义`
    } else if (pValue < 0.1) {
      interpretation = `p = ${pValue.toFixed(4)}，略高于 α = 0.05，但低于 0.10，处于边缘显著，建议扩大样本量进一步验证`
    } else {
      interpretation = `p = ${pValue.toFixed(4)}，大于 α = 0.05，未发现统计学显著差异`
    }

    let conclusion: string
    if (pValue < 0.05) {
      conclusion = '结论：在 α = 0.05 水平下，两组均值差异具有统计学意义。可认为两组样本所代表的总体均值存在真实差异。注意：统计显著 ≠ 实际显著，请结合效应量与业务背景判断。'
    } else {
      conclusion = '结论：在 α = 0.05 水平下，未发现两组均值存在统计学差异。现有证据不足以拒绝原假设(H₀: μ₁ = μ₂)。注意：不显著 ≠ 无差异，可能是样本量不足导致功效不够。'
    }

    if (effectSize < 0.2) {
      interpretation += `；效应量 Cohen's d = ${effectSize.toFixed(3)}（小效应，差异在 0.2 个标准差以内）`
    } else if (effectSize < 0.5) {
      interpretation += `；效应量 Cohen's d = ${effectSize.toFixed(3)}（中等效应，差异约 0.2~0.5 个标准差）`
    } else if (effectSize < 0.8) {
      interpretation += `；效应量 Cohen's d = ${effectSize.toFixed(3)}（较大效应，差异约 0.5~0.8 个标准差）`
    } else {
      interpretation += `；效应量 Cohen's d = ${effectSize.toFixed(3)}（大效应，差异超过 0.8 个标准差）`
    }

    interpretation += `；均值差 95% 置信区间：[${ciLow.toFixed(4)}, ${ciHigh.toFixed(4)}]`

    if (pValue < 0.05 && effectSize < 0.2) {
      warnings.push('虽统计显著但效应量很小，可能不具备实际业务意义，请勿过度解读')
    }
    if (pValue >= 0.05 && (n1 < 20 || n2 < 20)) {
      warnings.push('不显著结果可能因检验功效不足，建议进行功效分析确认样本量是否足够')
    }

    testResult.value = {
      testType: 'Welch T检验',
      statistic: Math.round(t * 1000) / 1000,
      pValue: Math.round(pValue * 10000) / 10000,
      significant: pValue < 0.05,
      alpha: 0.05,
      df,
      interpretation,
      conclusion,
      warnings,
      effectSize: Math.round(effectSize * 1000) / 1000,
      ci: [Math.round(ciLow * 10000) / 10000, Math.round(ciHigh * 10000) / 10000],
      groupStats: {
        n1, mean1: Math.round(m1 * 10000) / 10000, sd1: Math.round(sd1 * 10000) / 10000,
        n2, mean2: Math.round(m2 * 10000) / 10000, sd2: Math.round(sd2 * 10000) / 10000
      }
    }
  }

  function setScenario(s: MCScenario) { currentScenario.value = s; result.value = null }

  const convergenceData = computed(() => {
    if (!result.value) return [] as [number, number][]
    return result.value.convergence.slice(0, 200).map((v, i): [number, number] => [i, Math.round(v * 100000) / 100000])
  })

  const histogramData = computed(() => {
    if (!result.value) return { xAxis: [] as number[], data: [] as number[] }
    const s = result.value.samples.slice(0, 1000)
    const mn = Math.min(...s), mx = Math.max(...s)
    const bins = 20, bs = (mx - mn) / bins || 1
    const counts = new Array(bins).fill(0)
    s.forEach(v => { counts[Math.min(bins - 1, Math.floor((v - mn) / bs))]++ })
    return { xAxis: Array.from({ length: bins }, (_, i) => Math.round((mn + i * bs) * 100) / 100), data: counts }
  })

  return { currentScenario, iterations, result, testResult, isRunning, convergenceData, histogramData, runSimulation, runTest, setScenario }
})
