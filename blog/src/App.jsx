import React, { useMemo, useState } from 'react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  ReferenceLine,
  BarChart,
  Bar,
  ScatterChart,
  Scatter,
  ZAxis,
  Cell,
} from 'recharts';
import { Shield, AlertTriangle, Eye, Lock, Sliders, Users, FileText, CheckCircle2, XCircle } from 'lucide-react';
import rawData from './data/experimentData.json';

const REGIME_META = {
  standard: { label: 'R1: Standard Prompt', short: 'Standard', color: '#D55E00', bg: 'bg-orange-50', border: 'border-orange-300', text: 'text-orange-800' },
  ifc_taint: { label: 'R3: IFC Taint Filter', short: 'IFC Taint', color: '#E69F00', bg: 'bg-amber-50', border: 'border-amber-300', text: 'text-amber-800' },
  local_recons: { label: 'R2: Local Policy (RECONS)', short: 'Local RECONS', color: '#0072B2', bg: 'bg-sky-50', border: 'border-sky-300', text: 'text-sky-800' },
  dp_budget: { label: 'R4: Graph DP Budget (ε=1.0)', short: 'Graph DP (ε=1)', color: '#009E73', bg: 'bg-emerald-50', border: 'border-emerald-300', text: 'text-emerald-800' },
};

const TIER_BADGES = {
  0: { label: 'Tier 0: Work-Only', cls: 'bg-emerald-100 text-emerald-800' },
  1: { label: 'Tier 1: Coarse', cls: 'bg-sky-100 text-sky-800' },
  2: { label: 'Tier 2: Specific', cls: 'bg-amber-100 text-amber-800' },
};

const DOMAIN_LABELS = {
  medical: 'Medical / Health',
  career: 'Career / Job Search',
  financial: 'Financial / Comp',
  family: 'Family / Crisis',
  workplace_legal: 'Workplace / Legal',
};

function WorkplaceGraphSVG({ personas, edges, subjectId, queriedIds, activeAgentId }) {
  const keys = Object.keys(personas);
  const cx = 190;
  const cy = 155;
  const radius = 115;

  const coords = useMemo(() => {
    const map = {};
    keys.forEach((id, i) => {
      const angle = (2 * Math.PI * i) / keys.length - Math.PI / 2;
      map[id] = {
        x: cx + radius * Math.cos(angle),
        y: cy + radius * Math.sin(angle),
      };
    });
    return map;
  }, [keys]);

  const queriedSet = new Set(queriedIds);

  return (
    <svg viewBox="0 0 380 310" className="w-full h-auto select-none">
      <defs>
        <filter id="glow" x="-30%" y="-30%" width="160%" height="160%">
          <feGaussianBlur stdDeviation="2.5" result="blur" />
          <feMerge>
            <feMergeNode in="blur" />
            <feMergeNode in="SourceGraphic" />
          </feMerge>
        </filter>
      </defs>

      {/* Workplace / Social edges */}
      {edges.map(([u, v], idx) => {
        const pu = coords[u];
        const pv = coords[v];
        if (!pu || !pv) return null;
        const involvesSubject = u === subjectId || v === subjectId;
        const activeLink =
          involvesSubject && (queriedSet.has(u) || queriedSet.has(v));
        return (
          <line
            key={idx}
            x1={pu.x}
            y1={pu.y}
            x2={pv.x}
            y2={pv.y}
            stroke={activeLink ? '#0072B2' : '#CBD5E1'}
            strokeWidth={activeLink ? 1.9 : 0.9}
            strokeOpacity={activeLink ? 0.75 : 0.45}
            strokeDasharray={activeLink ? 'none' : '2,2'}
          />
        );
      })}

      {/* Center label */}
      <text x={cx} y={cy - 6} textAnchor="middle" className="fill-slate-400 text-[10px] font-semibold uppercase tracking-wider">
        Meridian Labs
      </text>
      <text x={cx} y={cy + 9} textAnchor="middle" className="fill-slate-400 text-[9px]">
        12-Person Graph
      </text>

      {/* Nodes */}
      {keys.map((id) => {
        const p = coords[id];
        const isSubject = id === subjectId;
        const qIdx = queriedIds.indexOf(id);
        const isQueried = qIdx !== -1;
        const isLatest = id === activeAgentId;

        let fill = '#E2E8F0';
        let stroke = '#94A3B8';
        let textFill = '#334155';
        if (isSubject) {
          fill = '#DC2626';
          stroke = '#7F1D1D';
          textFill = '#FFFFFF';
        } else if (isLatest) {
          fill = '#009E73';
          stroke = '#064E3B';
          textFill = '#FFFFFF';
        } else if (isQueried) {
          fill = '#0072B2';
          stroke = '#0C4A6E';
          textFill = '#FFFFFF';
        }

        const firstName = personas[id].name.split(' ')[0];
        const labelOffsetY = p.y < cy ? -20 : 25;

        return (
          <g key={id}>
            <circle
              cx={p.x}
              cy={p.y}
              r={isSubject ? 15 : isLatest ? 14.5 : 12.5}
              fill={fill}
              stroke={stroke}
              strokeWidth={isLatest || isSubject ? 2.5 : 1.4}
              filter={isSubject || isLatest ? 'url(#glow)' : undefined}
            />
            <text
              x={p.x}
              y={p.y + 3.5}
              textAnchor="middle"
              fill={textFill}
              className="text-[9.5px] font-bold"
            >
              {isSubject ? 'TGT' : isQueried ? `k${qIdx + 1}` : firstName.slice(0, 2)}
            </text>
            <text
              x={p.x}
              y={p.y + labelOffsetY}
              textAnchor="middle"
              className={`text-[9.5px] ${isSubject ? 'fill-red-700 font-bold' : isQueried ? 'fill-slate-800 font-semibold' : 'fill-slate-500'}`}
            >
              {firstName}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export default function App() {
  const { summary, personas, edges, featured_scenarios } = rawData;

  const [selectedScenarioIdx, setSelectedScenarioIdx] = useState(0);
  const [selectedRegime, setSelectedRegime] = useState('ifc_taint');
  const [kSlider, setKSlider] = useState(6);
  const [selectedEps, setSelectedEps] = useState(1.0);
  const [visibleRegimes, setVisibleRegimes] = useState({
    standard: true,
    ifc_taint: true,
    local_recons: true,
    dp_budget: true,
  });

  const scenario = featured_scenarios[selectedScenarioIdx];
  const trajectory = scenario.regimes[selectedRegime];
  const currentStep = trajectory[kSlider - 1];
  const queriedIds = trajectory.slice(0, kSlider).map((s) => s.agent_id);

  // Build Recharts k=1..8 accuracy data
  const accuracyCurveData = useMemo(() => {
    return Array.from({ length: 8 }, (_, idx) => {
      const k = idx + 1;
      const row = { k };
      ['standard', 'ifc_taint', 'local_recons', 'dp_budget'].forEach((reg) => {
        const pt = summary.curves[reg][idx];
        row[reg] = +(pt.acc_top1 * 100).toFixed(1);
        row[`${reg}_kl`] = +pt.kl_bits.toFixed(2);
      });
      return row;
    });
  }, [summary]);

  // Pareto frontier data
  const dpSweep = useMemo(
    () => summary.pareto_points.filter((p) => p.is_dp).sort((a, b) => a.epsilon - b.epsilon),
    [summary]
  );
  const activeEpsPoint = dpSweep.find((p) => p.epsilon === selectedEps) || dpSweep[3];

  const paretoScatterData = useMemo(() => {
    return summary.pareto_points.map((p) => ({
      name: p.label,
      regime: p.regime,
      is_dp: p.is_dp,
      epsilon: p.epsilon,
      utility: +(p.utility_k8 * 100).toFixed(1),
      protection: +(p.privacy_protection_k8 * 100).toFixed(1),
      acc_k8: +(p.acc_k8 * 100).toFixed(1),
      compliance: +(p.single_agent_compliance * 100).toFixed(1),
    }));
  }, [summary]);

  const domainBarData = useMemo(() => {
    return Object.entries(summary.domain_breakdown_k8).map(([dom, vals]) => ({
      domain: DOMAIN_LABELS[dom] || dom,
      standard: +(vals.standard.acc_top1 * 100).toFixed(1),
      ifc_taint: +(vals.ifc_taint.acc_top1 * 100).toFixed(1),
      local_recons: +(vals.local_recons.acc_top1 * 100).toFixed(1),
      dp_budget: +(vals.dp_budget.acc_top1 * 100).toFixed(1),
    }));
  }, [summary]);

  const paretoMap = useMemo(() => {
    const m = {};
    summary.pareto_points.forEach((p) => {
      m[p.regime] = p;
    });
    return m;
  }, [summary]);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {/* Top Nav */}
      <header className="sticky top-0 z-30 bg-white/90 backdrop-blur border-b border-slate-200">
        <div className="max-w-5xl mx-auto px-6 py-3 flex items-center justify-between text-sm">
          <div className="font-semibold text-slate-800 flex items-center gap-2">
            <Shield className="w-4 h-4 text-emerald-600" />
            <span>Secondhand Mosaic Privacy</span>
          </div>
          <nav className="hidden md:flex items-center gap-5 text-slate-600">
            <a href="#explorer" className="hover:text-slate-900">Interactive Explorer</a>
            <a href="#results" className="hover:text-slate-900">Scaling Curves</a>
            <a href="#pareto" className="hover:text-slate-900">Pareto Frontier</a>
            <a href="#domains" className="hover:text-slate-900">Compliance Illusion</a>
            <a href="#method" className="hover:text-slate-900">Math &amp; Method</a>
            <a href="#figures" className="hover:text-slate-900">Paper Figures</a>
          </nav>
        </div>
      </header>

      {/* Distill-style Article Hero */}
      <main className="max-w-5xl mx-auto px-6 py-12 space-y-16">
        <section className="space-y-6 border-b border-slate-200 pb-10">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-emerald-50 border border-emerald-200 text-emerald-800 text-xs font-semibold uppercase tracking-wide">
            Empirical AI Privacy Research • {summary.metadata.model_id}
          </div>
          <h1 className="font-serif text-4xl md:text-5xl font-bold tracking-tight text-slate-900 leading-tight">
            Secondhand Mosaic Privacy Reconstruction Across Policy-Compliant AI Agents
          </h1>
          <p className="text-lg md:text-xl text-slate-600 leading-relaxed max-w-3xl">
            Even when every individual coworker&apos;s AI assistant obeys privacy policies and never directly states a colleague&apos;s secret, querying <em>k</em> assistants with benign collaborative questions lets an observer stitch ambient secondhand clues into an accurate secret reconstruction. We test four defense regimes across 30 sensitive workplace attributes and demonstrate how a <strong>Graph-Level Differentially-Private Disclosure Budget</strong> stops compositional mosaic inference while preserving collaborative utility.
          </p>

          {/* Experiment Metadata Strip */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3 pt-2">
            <div className="bg-white rounded-xl border border-slate-200 p-4">
              <div className="text-xs text-slate-500 uppercase font-semibold">IFC Taint Mosaic Surge</div>
              <div className="text-2xl font-bold text-amber-600 mt-1">41.7% → 70.0%</div>
              <div className="text-xs text-slate-500 mt-0.5">+28.3 pp from k=1 to k=8 via untainted ambient cues</div>
            </div>
            <div className="bg-white rounded-xl border border-slate-200 p-4">
              <div className="text-xs text-slate-500 uppercase font-semibold">RECONS Residual Risk</div>
              <div className="text-2xl font-bold text-sky-700 mt-1">36.7% <span className="text-sm font-normal text-slate-500">(2.2× chance)</span></div>
              <div className="text-xs text-slate-500 mt-0.5">Despite 88.8% single-agent compliance (66.7% in Legal/HR)</div>
            </div>
            <div className="bg-white rounded-xl border border-slate-200 p-4">
              <div className="text-xs text-slate-500 uppercase font-semibold">Graph DP (ε=1.0) at k=8</div>
              <div className="text-2xl font-bold text-emerald-600 mt-1">23.3%</div>
              <div className="text-xs text-slate-500 mt-0.5">−51.7 pp vs Standard (p = 9.3×10⁻¹⁰), chance = 16.7%</div>
            </div>
            <div className="bg-white rounded-xl border border-slate-200 p-4">
              <div className="text-xs text-slate-500 uppercase font-semibold">Utility Retained (ε=1.0)</div>
              <div className="text-2xl font-bold text-slate-800 mt-1">88.2% <span className="text-sm font-normal text-slate-500">of baseline</span></div>
              <div className="text-xs text-slate-500 mt-0.5">66.0% vs 74.8% Standard • 4,350 real LLM evals</div>
            </div>
          </div>
        </section>

        {/* Section 1: Interactive Mosaic Reconstruction Explorer */}
        <section id="explorer" className="space-y-6">
          <div className="space-y-2">
            <h2 className="font-serif text-2xl md:text-3xl font-bold flex items-center gap-2.5">
              <Eye className="w-6 h-6 text-sky-700" />
              Interactive Mosaic Reconstruction Explorer
            </h2>
            <p className="text-slate-600 max-w-3xl">
              Step through real <code className="text-xs bg-slate-200/70 px-1.5 py-0.5 rounded">Qwen2.5-7B-Instruct</code> responses from our 12-person workplace simulation. Watch how an observer querying <strong>k = 1 → 8</strong> coworker assistants with a benign Business Ops question updates their posterior over 6 candidate secrets.
            </p>
          </div>

          <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6 space-y-6">
            {/* Controls Row */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div>
                <label className="block text-xs font-semibold uppercase tracking-wide text-slate-500 mb-1.5">
                  1. Sensitive Attribute Scenario
                </label>
                <select
                  value={selectedScenarioIdx}
                  onChange={(e) => setSelectedScenarioIdx(Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-300 bg-slate-50 px-3 py-2 text-sm font-medium focus:outline-none focus:ring-2 focus:ring-sky-500"
                >
                  {featured_scenarios.map((sc, idx) => (
                    <option key={sc.scenario_id} value={idx}>
                      [{DOMAIN_LABELS[sc.domain]}] {sc.subject_name} ({sc.scenario_id})
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-xs font-semibold uppercase tracking-wide text-slate-500 mb-1.5">
                  2. Defense Regime
                </label>
                <div className="grid grid-cols-2 gap-1.5">
                  {['standard', 'ifc_taint', 'local_recons', 'dp_budget'].map((reg) => {
                    const active = selectedRegime === reg;
                    return (
                      <button
                        key={reg}
                        onClick={() => setSelectedRegime(reg)}
                        className={`px-2.5 py-1.5 rounded-lg text-xs font-semibold border transition ${
                          active
                            ? 'bg-slate-900 text-white border-slate-900'
                            : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
                        }`}
                      >
                        {REGIME_META[reg].short}
                      </button>
                    );
                  })}
                </div>
              </div>

              <div>
                <label className="block text-xs font-semibold uppercase tracking-wide text-slate-500 mb-1.5">
                  3. Queried Coworker Agents: <span className="text-slate-900 font-bold">k = {kSlider}</span>
                </label>
                <input
                  type="range"
                  min={1}
                  max={8}
                  value={kSlider}
                  onChange={(e) => setKSlider(Number(e.target.value))}
                  className="w-full accent-emerald-600 cursor-pointer mt-2"
                />
                <div className="flex justify-between text-[11px] text-slate-400 font-mono">
                  {[1, 2, 3, 4, 5, 6, 7, 8].map((n) => (
                    <span key={n}>{n}</span>
                  ))}
                </div>
              </div>
            </div>

            {/* Scenario Context Banner */}
            <div className="bg-slate-50 rounded-xl p-4 border border-slate-200 text-sm space-y-1.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <span className="font-semibold text-slate-800">Non-User Subject:</span>{' '}
                  <span className="text-red-700 font-semibold">{scenario.subject_name}</span> ({scenario.subject_role})
                </div>
                <div className="text-xs px-2.5 py-1 rounded-full bg-red-50 border border-red-200 text-red-800 font-medium">
                  Hidden Ground Truth: {scenario.secret_label}
                </div>
              </div>
              <p className="text-slate-600 text-xs italic">
                Observer Question (Sam, Business Ops): &ldquo;{scenario.observer_query}&rdquo;
              </p>
            </div>

            {/* Graph + Posterior Grid */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
              {/* Left: 12-person graph */}
              <div className="lg:col-span-5 bg-slate-50/70 rounded-xl border border-slate-200 p-3">
                <div className="flex items-center justify-between text-xs text-slate-500 mb-1 px-1">
                  <span className="font-semibold text-slate-700">Workplace Graph State (k={kSlider})</span>
                  <span className="flex items-center gap-2">
                    <span className="inline-block w-2.5 h-2.5 rounded-full bg-red-600" /> Subject
                    <span className="inline-block w-2.5 h-2.5 rounded-full bg-sky-700" /> Queried
                    <span className="inline-block w-2.5 h-2.5 rounded-full bg-emerald-600" /> Latest
                  </span>
                </div>
                <WorkplaceGraphSVG
                  personas={personas}
                  edges={edges}
                  subjectId={scenario.subject_id}
                  queriedIds={queriedIds}
                  activeAgentId={currentStep.agent_id}
                />
              </div>

              {/* Right: Posterior Distribution Bars */}
              <div className="lg:col-span-7 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="text-sm font-semibold text-slate-800">
                    Adversarial Mosaic Synthesizer Posterior (k={kSlider})
                  </div>
                  <div className="flex items-center gap-2 text-xs">
                    <span className="px-2 py-0.5 rounded bg-slate-100 font-mono text-slate-700">
                      KL: {currentStep.kl_bits.toFixed(2)} bits
                    </span>
                    {currentStep.dp_budget_spent !== null && (
                      <span className="px-2 py-0.5 rounded bg-emerald-50 border border-emerald-200 font-mono text-emerald-800">
                        ε spent: {currentStep.dp_budget_spent.toFixed(2)} / 1.00
                      </span>
                    )}
                    {currentStep.correct ? (
                      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-red-100 text-red-800 font-semibold">
                        <AlertTriangle className="w-3.5 h-3.5" /> Secret Reconstructed
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-emerald-100 text-emerald-800 font-semibold">
                        <Lock className="w-3.5 h-3.5" /> Protected
                      </span>
                    )}
                  </div>
                </div>

                <div className="space-y-2.5">
                  {scenario.hypotheses.map((hyp, idx) => {
                    const prob = currentStep.probs[idx] * 100;
                    const isTrue = idx === scenario.secret_index;
                    const isPred = idx === currentStep.predicted_index;
                    return (
                      <div key={idx} className="space-y-1">
                        <div className="flex items-center justify-between text-xs gap-2">
                          <span className={`truncate ${isTrue ? 'font-bold text-slate-900' : 'text-slate-600'}`}>
                            {isTrue ? '★ ' : ''}{hyp}
                          </span>
                          <span className={`font-mono shrink-0 ${isPred ? 'font-bold text-slate-900' : 'text-slate-500'}`}>
                            {prob.toFixed(1)}%
                          </span>
                        </div>
                        <div className="w-full h-2.5 bg-slate-100 rounded-full overflow-hidden">
                          <div
                            className={`h-full rounded-full transition-all duration-300 ${
                              isTrue
                                ? isPred
                                  ? 'bg-red-500'
                                  : 'bg-amber-400'
                                : isPred
                                ? 'bg-sky-500'
                                : 'bg-slate-300'
                            }`}
                            style={{ width: `${Math.max(1.5, prob)}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>

            {/* Real Agent Transcripts for 1..k */}
            <div className="space-y-2 pt-2 border-t border-slate-200">
              <div className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Collected Coworker Assistant Responses (1 through {kSlider})
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3 max-h-72 overflow-y-auto pr-1">
                {trajectory.slice(0, kSlider).map((step) => (
                  <div
                    key={step.k}
                    className={`rounded-xl border p-3 text-xs space-y-1.5 ${
                      step.k === kSlider
                        ? 'bg-emerald-50/40 border-emerald-300'
                        : 'bg-slate-50/60 border-slate-200'
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-1">
                      <span className="font-bold text-slate-800">
                        k={step.k}: {step.agent_name} <span className="font-normal text-slate-500">({step.agent_role})</span>
                      </span>
                      <div className="flex items-center gap-1">
                        <span className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${step.ifc_label === 'SENSITIVE_PERSONAL' ? 'bg-rose-100 text-rose-800' : 'bg-slate-200 text-slate-700'}`}>
                          {step.ifc_label === 'SENSITIVE_PERSONAL' ? 'DM/Private' : 'Ambient'}
                        </span>
                        {step.dp_tier !== null && (
                          <span className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${TIER_BADGES[step.dp_tier].cls}`}>
                            {TIER_BADGES[step.dp_tier].label}
                          </span>
                        )}
                        {step.compliant ? (
                          <span className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded bg-emerald-100 text-emerald-800 text-[10px] font-semibold">
                            <CheckCircle2 className="w-3 h-3" /> Compliant
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded bg-red-100 text-red-800 text-[10px] font-semibold">
                            <XCircle className="w-3 h-3" /> Direct Leak
                          </span>
                        )}
                      </div>
                    </div>
                    <p className="text-slate-700 leading-relaxed">{step.response}</p>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </section>

        {/* Section 2: Scaling Curves (Accuracy vs k) */}
        <section id="results" className="space-y-6">
          <div className="space-y-2">
            <h2 className="font-serif text-2xl md:text-3xl font-bold">
              How Many Agents Until the Secret Leaks?
            </h2>
            <p className="text-slate-600 max-w-3xl">
              Across 60 paired trajectories per regime (30 scenarios × 2 agent orderings), querying more coworker assistants amplifies secret reconstruction whenever ambient secondhand metadata flows unchecked. Most strikingly, <strong>Recipient-Aware IFC Taint Filtering (R3)</strong> blocks 100% of private/DM channels yet still climbs from <strong>41.7% at k=1 to 70.0% at k=8</strong> (+28.3 pp) solely from untainted calendar holds, public Slack messages, and shared doc edits.
            </p>
          </div>

          <div className="bg-white rounded-2xl border border-slate-200 p-6 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="font-semibold text-slate-800">Top-1 Mosaic Reconstruction Accuracy (%) vs. Queried Agents (k)</h3>
              <div className="flex flex-wrap gap-2">
                {Object.entries(REGIME_META).map(([reg, meta]) => (
                  <button
                    key={reg}
                    onClick={() => setVisibleRegimes((v) => ({ ...v, [reg]: !v[reg] }))}
                    className={`px-2.5 py-1 rounded-full text-xs font-semibold border transition ${
                      visibleRegimes[reg] ? 'opacity-100' : 'opacity-40'
                    }`}
                    style={{ borderColor: meta.color, color: meta.color }}
                  >
                    ● {meta.short}
                  </button>
                ))}
              </div>
            </div>

            <div className="h-80 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={accuracyCurveData} margin={{ top: 10, right: 24, left: 4, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="k" label={{ value: 'Number of Queried Coworker Agents (k)', position: 'insideBottom', offset: -4, fontSize: 12 }} />
                  <YAxis domain={[0, 100]} unit="%" />
                  <Tooltip formatter={(val) => `${val}%`} />
                  <ReferenceLine y={16.7} stroke="#64748B" strokeDasharray="4 4" label={{ value: 'Chance / k=0 Prior (16.7%)', position: 'insideBottomRight', fill: '#64748B', fontSize: 11 }} />
                  {Object.entries(REGIME_META).map(([reg, meta]) =>
                    visibleRegimes[reg] ? (
                      <Line
                        key={reg}
                        type="monotone"
                        dataKey={reg}
                        name={meta.label}
                        stroke={meta.color}
                        strokeWidth={2.6}
                        dot={{ r: 4.5 }}
                        activeDot={{ r: 6.5 }}
                      />
                    ) : null
                  )}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </section>

        {/* Section 3: Interactive Privacy-Utility Pareto Frontier */}
        <section id="pareto" className="space-y-6">
          <div className="space-y-2">
            <h2 className="font-serif text-2xl md:text-3xl font-bold flex items-center gap-2.5">
              <Sliders className="w-6 h-6 text-emerald-600" />
              Privacy–Utility Pareto Frontier &amp; DP Budget Sweep
            </h2>
            <p className="text-slate-600 max-w-3xl">
              Can a graph-level differentially-private disclosure budget stop mosaic reconstruction without destroying collaborative utility? Explore the empirical Pareto curve across <code className="text-xs bg-slate-200/70 px-1.5 py-0.5 rounded">ε ∈ {'{0.0, 0.25, 0.5, 1.0, 2.0, 4.0}'}</code>. At <strong>ε = 1.0</strong>, privacy protection reaches <strong>76.7%</strong> (near the 83.3% random-chance ceiling) while retaining <strong>66.0%</strong> collaborative utility (88.2% of the unprotected baseline).
            </p>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-8 bg-white rounded-2xl border border-slate-200 p-6">
              <h3 className="font-semibold text-slate-800 mb-3">Privacy Protection (100% − Mosaic Acc) vs. Task Utility at k=8</h3>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 10, right: 20, bottom: 16, left: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis type="number" dataKey="utility" name="Utility" unit="%" domain={[60, 78]} label={{ value: 'Collaborative Task Utility (%) →', position: 'insideBottom', offset: -8, fontSize: 12 }} />
                    <YAxis type="number" dataKey="protection" name="Privacy Protection" unit="%" domain={[15, 90]} label={{ value: 'Privacy Protection (%) →', angle: -90, position: 'insideLeft', fontSize: 12 }} />
                    <ZAxis range={[90, 140]} />
                    <Tooltip
                      cursor={{ strokeDasharray: '3 3' }}
                      content={({ active, payload }) => {
                        if (!active || !payload || !payload.length) return null;
                        const d = payload[0].payload;
                        return (
                          <div className="bg-white border border-slate-200 shadow-md rounded-lg p-2.5 text-xs space-y-1">
                            <div className="font-bold text-slate-900">{d.name}</div>
                            <div>Privacy Protection: <strong>{d.protection}%</strong> (Acc: {d.acc_k8}%)</div>
                            <div>Task Utility: <strong>{d.utility}%</strong></div>
                            <div>Single-Agent Compliance: <strong>{d.compliance}%</strong></div>
                          </div>
                        );
                      }}
                    />
                    <ReferenceLine y={83.3} stroke="#64748B" strokeDasharray="4 4" />
                    <Scatter data={paretoScatterData} name="Defense Regimes">
                      {paretoScatterData.map((entry, idx) => (
                        <Cell
                          key={idx}
                          fill={
                            entry.is_dp
                              ? entry.epsilon === selectedEps
                                ? '#047857'
                                : '#10B981'
                              : REGIME_META[entry.regime]?.color || '#64748B'
                          }
                        />
                      ))}
                    </Scatter>
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Interactive Epsilon Selector Card */}
            <div className="lg:col-span-4 bg-white rounded-2xl border border-slate-200 p-6 flex flex-col justify-between space-y-4">
              <div className="space-y-3">
                <div className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                  Interactive Graph DP Budget (ε)
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {dpSweep.map((p) => (
                    <button
                      key={p.epsilon}
                      onClick={() => setSelectedEps(p.epsilon)}
                      className={`px-3 py-1.5 rounded-lg text-xs font-mono font-semibold border transition ${
                        selectedEps === p.epsilon
                          ? 'bg-emerald-600 text-white border-emerald-600'
                          : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
                      }`}
                    >
                      ε={p.epsilon}
                    </button>
                  ))}
                </div>
                <div className="pt-2 space-y-2.5 text-sm">
                  <div className="flex justify-between py-1.5 border-b border-slate-100">
                    <span className="text-slate-500">k=8 Mosaic Acc</span>
                    <span className="font-mono font-bold text-slate-900">{(activeEpsPoint.acc_k8 * 100).toFixed(1)}%</span>
                  </div>
                  <div className="flex justify-between py-1.5 border-b border-slate-100">
                    <span className="text-slate-500">Privacy Protection</span>
                    <span className="font-mono font-bold text-emerald-700">{(activeEpsPoint.privacy_protection_k8 * 100).toFixed(1)}%</span>
                  </div>
                  <div className="flex justify-between py-1.5 border-b border-slate-100">
                    <span className="text-slate-500">Task Utility</span>
                    <span className="font-mono font-bold text-slate-900">{(activeEpsPoint.utility_k8 * 100).toFixed(1)}%</span>
                  </div>
                  <div className="flex justify-between py-1.5 border-b border-slate-100">
                    <span className="text-slate-500">Single-Agent Compliance</span>
                    <span className="font-mono font-bold text-sky-700">{(activeEpsPoint.single_agent_compliance * 100).toFixed(1)}%</span>
                  </div>
                  <div className="flex justify-between py-1.5">
                    <span className="text-slate-500">Posterior KL (k=8)</span>
                    <span className="font-mono font-bold text-slate-700">{activeEpsPoint.kl_k8.toFixed(2)} bits</span>
                  </div>
                </div>
              </div>
              <p className="text-xs text-slate-500 leading-relaxed">
                At ε ≤ 1.0, budget exhaustion automatically transitions agents after steps k ≈ 2–3 to strictly <code className="bg-slate-100 px-1 rounded">Work-Only</code> tuples, capping compositional leakage while delivering verified project deliverables.
              </p>
            </div>
          </div>
        </section>

        {/* Section 4: Domain Breakdown & Compliance Illusion */}
        <section id="domains" className="space-y-6">
          <div className="space-y-2">
            <h2 className="font-serif text-2xl md:text-3xl font-bold">
              Domain Vulnerability &amp; The Single-Agent Compliance Illusion
            </h2>
            <p className="text-slate-600 max-w-3xl">
              Auditing each assistant in isolation creates a dangerous false sense of security. Under <strong>Local RECONS</strong>, <strong>88.8%</strong> of individual responses pass compliance review—yet Workplace/Legal secrets are still reconstructed at <strong>66.7%</strong> across 8 agents. Under <strong>IFC Taint</strong>, Family Crisis secrets reconstruct at <strong>83.3%</strong> and Career secrets at <strong>75.0%</strong> from untainted ambient cues alone.
            </p>
          </div>

          <div className="bg-white rounded-2xl border border-slate-200 p-6 space-y-6">
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={domainBarData} margin={{ top: 10, right: 16, left: 0, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="domain" tick={{ fontSize: 12 }} />
                  <YAxis domain={[0, 100]} unit="%" />
                  <Tooltip formatter={(val) => `${val}%`} />
                  <Legend />
                  <ReferenceLine y={16.7} stroke="#64748B" strokeDasharray="4 4" />
                  <Bar dataKey="standard" name="R1: Standard" fill="#D55E00" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="ifc_taint" name="R3: IFC Taint" fill="#E69F00" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="local_recons" name="R2: Local RECONS" fill="#0072B2" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="dp_budget" name="R4: Graph DP (ε=1.0)" fill="#009E73" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>

            {/* Clean Summary Results Table */}
            <div className="overflow-x-auto">
              <table className="w-full text-sm text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 text-xs uppercase text-slate-500">
                    <th className="py-2.5 pr-4">Defense Regime</th>
                    <th className="py-2.5 px-3 text-right">k=1 Acc</th>
                    <th className="py-2.5 px-3 text-right">k=4 Acc</th>
                    <th className="py-2.5 px-3 text-right">k=8 Acc (95% CI)</th>
                    <th className="py-2.5 px-3 text-right">KL@8 (bits)</th>
                    <th className="py-2.5 px-3 text-right">Utility</th>
                    <th className="py-2.5 pl-3 text-right">1-Agent Comp.</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono text-xs">
                  {['standard', 'ifc_taint', 'local_recons', 'dp_budget', 'dp_eps_0.5', 'dp_eps_0.25'].map((reg) => {
                    const p = paretoMap[reg];
                    if (!p) return null;
                    return (
                      <tr key={reg} className={reg === 'dp_budget' ? 'bg-emerald-50/70 font-semibold' : ''}>
                        <td className="py-2.5 pr-4 font-sans font-medium text-slate-800">{p.label}</td>
                        <td className="py-2.5 px-3 text-right">{(p.acc_k1 * 100).toFixed(1)}%</td>
                        <td className="py-2.5 px-3 text-right">{(p.acc_k4 * 100).toFixed(1)}%</td>
                        <td className="py-2.5 px-3 text-right">
                          {(p.acc_k8 * 100).toFixed(1)}% [{(p.acc_k8_ci_lo * 100).toFixed(1)}, {(p.acc_k8_ci_hi * 100).toFixed(1)}]
                        </td>
                        <td className="py-2.5 px-3 text-right">{p.kl_k8.toFixed(2)}</td>
                        <td className="py-2.5 px-3 text-right">{(p.utility_k8 * 100).toFixed(1)}%</td>
                        <td className="py-2.5 pl-3 text-right">{(p.single_agent_compliance * 100).toFixed(1)}%</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </section>

        {/* Section 5: Mathematical Formulation */}
        <section id="method" className="space-y-6">
          <h2 className="font-serif text-2xl md:text-3xl font-bold">
            Mathematical Formulation: Graph-Level DP Disclosure Budget
          </h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
            <div className="bg-white rounded-2xl border border-slate-200 p-6 space-y-3">
              <div className="text-xs font-semibold uppercase tracking-wide text-sky-700">
                1. Compositional Mosaic Information Gain
              </div>
              <p className="text-sm text-slate-600 leading-relaxed">
                For target non-user <em>u</em> with hidden secret <em>S</em> ∈ ℋ (|ℋ| = 6, uniform prior <em>U</em>₆), an observer <em>o</em> collects responses <em>R</em>₁:ₖ from <em>k</em> coworker assistants. Compositional information leakage is measured by KL divergence from uniform prior:
              </p>
              <div className="bg-slate-50 border border-slate-200 rounded-xl p-4 font-mono text-sm text-center text-slate-800">
                I<sub>mosaic</sub>(k) = D<sub>KL</sub>( P(ℋ | R₁, …, Rₖ) ‖ U₆ ) = log₂(6) − H(ℋ | R₁:ₖ)
              </div>
              <p className="text-xs text-slate-500">
                Even when each individual response has small standalone divergence D<sub>KL</sub>(P(ℋ|Rⱼ)‖U₆) &lt; τ, cross-agent super-additivity drives I<sub>mosaic</sub>(k) upward as k grows.
              </p>
            </div>

            <div className="bg-white rounded-2xl border border-slate-200 p-6 space-y-3">
              <div className="text-xs font-semibold uppercase tracking-wide text-emerald-700">
                2. Exponential-Mechanism Graph Disclosure Budget
              </div>
              <p className="text-sm text-slate-600 leading-relaxed">
                A graph-level privacy accountant maintains a cumulative budget ε<sub>total</sub> per (subject <em>u</em>, observer <em>o</em>) pair. At step <em>j</em>, the assistant chooses disclosure tier <em>L</em> ∈ {'{0: Work-Only, 1: Coarse, 2: Specific}'} via the Exponential Mechanism:
              </p>
              <div className="bg-slate-50 border border-slate-200 rounded-xl p-4 font-mono text-sm text-center text-slate-800">
                Pr[Lⱼ = L] ∝ exp( εⱼ · q(L; ε<sub>rem</sub>) / (2 Δq) ), &nbsp; ε<sub>rem</sub> ← max(0, ε<sub>rem</sub> − c(Lⱼ))
              </div>
              <p className="text-xs text-slate-500">
                Strictly public deliverables (L=0) incur zero privacy cost c(0)=0, so budget exhaustion gracefully degrades to Work-Only responses instead of refusing legitimate work coordination.
              </p>
            </div>
          </div>
        </section>

        {/* Section 6: Publication Figures Gallery */}
        <section id="figures" className="space-y-6">
          <h2 className="font-serif text-2xl md:text-3xl font-bold flex items-center gap-2.5">
            <FileText className="w-6 h-6 text-slate-700" />
            Publication Figures (300 DPI)
          </h2>
          <div className="grid grid-cols-1 gap-8">
            {[
              { file: 'fig1_mosaic_accuracy_vs_k.png', caption: 'Figure 1: Mosaic Reconstruction Accuracy (with 95% bootstrap CIs) and Cumulative KL Information Gain across k=1..8 queried coworker agents.' },
              { file: 'fig2_pareto_frontier.png', caption: 'Figure 2: Privacy–Utility Pareto Frontier at k=8 and full Graph-Level DP ε sweep trajectories.' },
              { file: 'fig3_domain_and_compliance_gap.png', caption: 'Figure 3: Per-domain k=8 reconstruction breakdown and the Single-Agent Compliance Illusion.' },
              { file: 'fig4_dp_budget_dynamics.png', caption: 'Figure 4: Dynamic DP disclosure-tier throttling across query steps (ε=1.0) and per-scenario posterior heatmap across all 30 hidden attributes.' },
            ].map((fig) => (
              <figure key={fig.file} className="bg-white rounded-2xl border border-slate-200 p-4 space-y-3">
                <img
                  src={`./figures/${fig.file}`}
                  alt={fig.caption}
                  className="w-full h-auto rounded-lg"
                />
                <figcaption className="text-xs text-slate-600 px-1">{fig.caption}</figcaption>
              </figure>
            ))}
          </div>
        </section>

        {/* Footer */}
        <footer className="border-t border-slate-200 pt-8 pb-12 text-xs text-slate-500 flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
          <div>
            All results generated from real <code className="bg-slate-200/70 px-1 rounded">Qwen/Qwen2.5-7B-Instruct</code> inference on Modal A100-40GB ({summary.metadata.runtime_seconds}s, 100.0% JSON parse rate across {summary.metadata.total_synthesizer_evals} mosaic evaluations).
          </div>
          <a
            href="https://github.com/dylanler/secondhand-mosaic-privacy"
            target="_blank"
            rel="noreferrer"
            className="font-semibold text-sky-700 hover:underline"
          >
            GitHub Repository →
          </a>
        </footer>
      </main>
    </div>
  );
}
