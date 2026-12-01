import { eventLabels, incidentEvents, incidentOperationLabel, symptoms, type Incident } from './fleet'

export type EvidenceReport = {
  example: number;
  actualLabel: string | null;
  models: { name: string; category: string; score: number; modelName: string; sha256: string }[];
  probe: null | {
    label: string;
    target: string;
    features: { name: string; original: number; adjusted: number }[];
    models: { name: string; original_class: string; adjusted_class: string; score_before: number; score_after: number }[];
  };
};

const escapeHtml = (value: unknown): string => String(value).replace(/[&<>"']/g, char => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
})[char]!);
const number = (value: number): string => Number.isFinite(value) ? String(value) : 'Unavailable';
const percent = (value: number): string => Number.isFinite(value) ? `${(value * 100).toFixed(2)}%` : 'Unavailable';
const delta = (before: number, after: number): string => {
  if (!Number.isFinite(before) || !Number.isFinite(after)) return 'Unavailable';
  const change = (after - before) * 100;
  return `${change > 0 ? '+' : ''}${change.toFixed(2)} pp`;
};
const binaryFlag = (category: string): string => category === 'BenignTraffic' ? 'No' : 'Yes';

/** Build a self-contained report from the currently revealed comparison state. */
export function reportHtml(report: EvidenceReport): string {
  const actual = report.actualLabel;
  const predictionRows = report.models.map(model => {
    const correctness = actual === null ? 'Label hidden' :
      model.category === actual ? 'Correct' : 'Incorrect';
    return `<tr><td>${escapeHtml(model.name)}</td><td>${escapeHtml(model.category)}</td><td>${percent(model.score)}</td><td>${binaryFlag(model.category)}</td><td>${correctness}</td></tr>`;
  }).join('');
  const identities = report.models.map(model =>
    `<div class="identity"><strong>${escapeHtml(model.name)}</strong><span>${escapeHtml(model.modelName)}</span><span class="hash">SHA-256: ${escapeHtml(model.sha256)}</span></div>`
  ).join('');
  const probe = report.probe === null ? '<p class="muted">No input sensitivity result was included.</p>' : `
    <p><strong>Input group</strong> ${escapeHtml(report.probe.label)} <span class="separator">·</span> <strong>Tracked class</strong> ${escapeHtml(report.probe.target)}</p>
    <h3>Replaced measurements</h3><p class="muted">Zero means the training average in these standardized inputs.</p>
    ${report.probe.features.length ? `<table><thead><tr><th>Measurement</th><th>Original</th><th>Adjusted</th></tr></thead><tbody>${report.probe.features.map(feature => `<tr><td>${escapeHtml(feature.name)}</td><td>${number(feature.original)}</td><td>${number(feature.adjusted)}</td></tr>`).join('')}</tbody></table>` : '<p class="muted">No measurements recorded.</p>'}
    <h3>Model response</h3>
    ${report.probe.models.length ? `<table><thead><tr><th>Model</th><th>Original class</th><th>Adjusted class</th><th>Before</th><th>After</th><th>Change</th></tr></thead><tbody>${report.probe.models.map(model => `<tr><td>${escapeHtml(model.name)}</td><td>${escapeHtml(model.original_class)}</td><td>${escapeHtml(model.adjusted_class)}</td><td>${percent(model.score_before)}</td><td>${percent(model.score_after)}</td><td>${delta(model.score_before, model.score_after)}</td></tr>`).join('')}</tbody></table>` : '<p class="muted">No model responses recorded.</p>'}`;
  return `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>PRIVATE SHIELD evidence report</title>
<style>
:root{color-scheme:light;font-family:Arial,Helvetica,sans-serif;color:#182431;background:#eef2f5}*{box-sizing:border-box}body{margin:0;padding:24px;line-height:1.4}.page{max-width:1050px;margin:auto;background:white;padding:36px;box-shadow:0 4px 24px #14233118}header{border-bottom:2px solid #244f64;padding-bottom:14px}h1{font-size:24px;margin:0 0 4px}h2{font-size:16px;margin:22px 0 8px;color:#244f64}h3{font-size:13px;margin:14px 0 5px}p{margin:6px 0;font-size:13px}.eyebrow{font-size:11px;letter-spacing:.12em;font-weight:bold;color:#426678}.muted{color:#5c6871}.separator{padding:0 6px;color:#89949b}table{width:100%;border-collapse:collapse;font-size:12px;table-layout:auto}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid #dce4e8;vertical-align:top;overflow-wrap:anywhere}th{background:#f1f5f7;color:#314c5b;font-size:11px}td{color:#24323a}.identities{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:8px}.identity{background:#f5f8f9;padding:8px 10px;font-size:12px;min-width:0}.identity span{display:block}.hash{font-family:monospace;overflow-wrap:anywhere;font-size:10px;margin-top:3px}.note{border-top:1px solid #dce4e8;margin-top:20px;padding-top:8px;font-size:11px;color:#59666e}@media(max-width:600px){body{padding:0}.page{padding:18px;box-shadow:none}table{font-size:11px}th,td{padding:5px 3px}}@media print{@page{size:auto;margin:10mm}body{padding:0;background:white}.page{max-width:none;padding:0;box-shadow:none}h2{margin-top:12px}h3{margin-top:8px}th,td{padding:4px 6px}.identity{break-inside:avoid}.note{margin-top:10px} }
</style></head><body><main class="page"><header><div class="eyebrow">PRIVATE SHIELD</div><h1>Model comparison report</h1><p>Example ${escapeHtml(number(report.example))}</p></header>
<section><h2>Original predictions</h2><p><strong>Recorded label</strong> ${actual === null ? 'Hidden when exported' : escapeHtml(actual)}</p>
${report.models.length ? `<table><thead><tr><th>Model</th><th>Predicted category</th><th>Score</th><th>Flagged</th><th>Correctness</th></tr></thead><tbody>${predictionRows}</tbody></table>` : '<p class="muted">No model predictions recorded.</p>'}</section>
<section><h2>Model identity</h2><div class="identities">${identities || '<p class="muted">No model identities recorded.</p>'}</div></section>
<section><h2>Input sensitivity</h2>${probe}</section>
<footer class="note">This report covers one selected validation record and any input sensitivity measurements collected for it.</footer>
</main></body></html>`;
}

/** Download the report locally without sending its contents to a server. */
export function saveEvidenceReport(report: EvidenceReport): void {
  downloadHtml(reportHtml(report), `private-shield-example-${Number.isFinite(report.example) ? report.example : 'report'}.html`);
}

function downloadHtml(content: string, filename: string): void {
  const blob = new Blob([content], { type: 'text/html;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}

export function downloadIncident(incident: Incident) {
  const item = (values: unknown[]) => `<tr>${values.map(value => `<td>${escapeHtml(value)}</td>`).join('')}</tr>`
  const checks = incident.checks.map(check => item([symptoms[check.kind].title, check.observed, check.limit])).join('')
  const activity = incidentEvents(incident).map(event => item([event.at, eventLabels[event.name], event.actor])).join('')
  const content = `<!doctype html><html lang="en"><meta charset="utf-8"><title>PRIVATE SHIELD incident</title>
  <style>body{margin:2rem auto;max-width:56rem;padding:0 1rem;color:#16232c;font:16px system-ui}table{width:100%;border-collapse:collapse}td,th{padding:.7rem;text-align:left;border-bottom:1px solid #d5dce2}h2{margin-top:2rem}</style>
  <main><h1>PRIVATE SHIELD incident report</h1><p>${escapeHtml(incident.device_name)} · ${escapeHtml(incident.outcome)}</p>
  <p>Confirmed ${escapeHtml(incident.confirmed_at)} · Warning to alert ${escapeHtml(incident.confirmation_seconds)} s</p>
  <p>Run ${escapeHtml(incidentOperationLabel(incident.operation))} · Approved by ${escapeHtml(incident.approved_by ?? '—')}</p>
  <h2>Checks that triggered the alert</h2><table><thead><tr><th>Symptom</th><th>Observed</th><th>Limit</th></tr></thead><tbody>${checks}</tbody></table>
  <h2>Action history</h2><table><thead><tr><th>Time (UTC)</th><th>Action</th><th>Source</th></tr></thead><tbody>${activity}</tbody></table></main></html>`
  downloadHtml(content, `private-shield-incident-${incident.id}.html`)
}
