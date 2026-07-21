const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  AlignmentType, BorderStyle, WidthType, LevelFormat, PageBreak
} = require('docx');
const fs = require('fs');

// ── Colours ───────────────────────────────────────────────────────────────────
const NAVY   = "1B3A6B";
const GREEN  = "15803D";
const AMBER  = "B45309";
const RED    = "B91C1C";
const BLUE   = "1D4ED8";
const PURPLE = "6B21A8";
const DGRAY  = "1E293B";
const MGRAY  = "64748B";
const LGRAY  = "94A3B8";
const RULE   = "CBD5E1";
const WHITE  = "FFFFFF";
const LBLUE  = "EEF4FF";
const LGREEN = "F0FDF4";
const LAMBER = "FFFBEB";
const LRED   = "FEF2F2";
const LPURP  = "FAF5FF";
const LNAVY  = "EEF2FF";

const border  = (col = RULE) => ({ style: BorderStyle.SINGLE, size: 1, color: col });
const noBorder = () => ({ style: BorderStyle.NONE, size: 0, color: WHITE });

function r(text, opts = {}) {
  return new TextRun({ text, font: "Calibri", size: 21, color: DGRAY, ...opts });
}
function p(children, opts = {}) {
  return new Paragraph({ children: Array.isArray(children) ? children : [children], ...opts });
}
function blank(sp = 80) {
  return new Paragraph({ children: [], spacing: { before: sp, after: sp } });
}
function sectionLabel(num, text, tag) {
  return new Paragraph({
    children: [
      r(`${num.toString().padStart(2,'0')}  `, { bold: true, size: 19, color: LGRAY }),
      r(text, { bold: true, size: 24, color: NAVY }),
      r(`  ${tag}`, { size: 17, color: LGRAY, italics: true }),
    ],
    spacing: { before: 340, after: 100 },
    border: { bottom: { style: BorderStyle.SINGLE, size: 3, color: RULE, space: 4 } },
  });
}
function body(text, opts = {}) {
  return new Paragraph({
    children: [r(text, { size: 21, ...opts })],
    spacing: { before: 40, after: 80 },
    alignment: AlignmentType.BOTH,
  });
}
function bullet(label, text) {
  return new Paragraph({
    numbering: { reference: "bullets", level: 0 },
    spacing: { before: 30, after: 50 },
    children: label
      ? [r(label + ": ", { bold: true, size: 21 }), r(text, { size: 21 })]
      : [r(text, { size: 21 })],
  });
}

// ── Scorecard metrics row ─────────────────────────────────────────────────────
function scorecardRow(metrics) {
  const colW = Math.floor(9200 / metrics.length);
  return new Table({
    width: { size: 9200, type: WidthType.DXA },
    columnWidths: metrics.map(() => colW),
    rows: [new TableRow({
      children: metrics.map(m => new TableCell({
        width: { size: colW, type: WidthType.DXA },
        shading: { type: "clear", fill: m.bg || LBLUE },
        borders: { top: border(m.color || NAVY), bottom: border(m.color || NAVY), left: border(m.color || NAVY), right: border(m.color || NAVY) },
        margins: { top: 100, bottom: 100, left: 100, right: 100 },
        children: [
          p([r(m.value, { bold: true, size: 40, color: m.color || NAVY })], { alignment: AlignmentType.CENTER }),
          p([r(m.label, { size: 17, color: MGRAY })], { alignment: AlignmentType.CENTER }),
          p([r(m.sub || "", { size: 15, color: LGRAY })], { alignment: AlignmentType.CENTER }),
        ]
      }))
    })]
  });
}

// ── Root cause table (page 1) ─────────────────────────────────────────────────
function rootCauseTable(flagged, rootCauseSummary) {
  const RC_COLORS = {
    assignee_overloaded: RED,
    scope_creep:         AMBER,
    late_handoff:        BLUE,
    dependency_delay:    PURPLE,
    hygiene_issue:       GREEN,
  };
  const RC_DESC = {
    assignee_overloaded: "Assignee was working on other tickets during the delay window",
    scope_creep:         "Ticket added to sprint after sprint start date",
    late_handoff:        "Previous workflow stage took longer than expected",
    dependency_delay:    "External blocker or dependency prevented progress",
    hygiene_issue:       "Ticket state was not updated promptly",
  };

  const total  = Object.values(rootCauseSummary).reduce((a, b) => a + b, 0);
  const sorted = Object.entries(rootCauseSummary).sort(([, a], [, b]) => b - a);

  // Summary row
  const sumCols = [2600, 700, 700, 4600];
  const sumHeader = new TableRow({
    children: ["Root Cause", "Issues", "Share", "What it means"].map((h, i) =>
      new TableCell({
        width: { size: sumCols[i], type: WidthType.DXA },
        shading: { type: "clear", fill: NAVY },
        borders: { top: border(NAVY), bottom: border(NAVY), left: border(NAVY), right: border(NAVY) },
        margins: { top: 70, bottom: 70, left: 100, right: 100 },
        children: [p([r(h, { bold: true, size: 18, color: WHITE })])]
      })
    )
  });

  const sumRows = sorted.map(([cause, count]) => {
    const pct   = Math.round(count / total * 100);
    const color = RC_COLORS[cause] || MGRAY;
    const label = cause.replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase());
    const desc  = RC_DESC[cause] || "";
    const bg    = cause === "assignee_overloaded" ? LRED
                : cause === "scope_creep"         ? LAMBER
                : cause === "late_handoff"         ? LBLUE
                : cause === "dependency_delay"     ? LPURP
                : LGREEN;

    return new TableRow({ children: [
      new TableCell({ width: { size: sumCols[0], type: WidthType.DXA }, shading: { type: "clear", fill: bg }, borders: { top: border(color), bottom: border(color), left: border(color), right: border(color) }, margins: { top: 70, bottom: 70, left: 100, right: 100 }, children: [p([r(label, { bold: true, size: 18, color })])] }),
      new TableCell({ width: { size: sumCols[1], type: WidthType.DXA }, shading: { type: "clear", fill: bg }, borders: { top: border(color), bottom: border(color), left: border(color), right: border(color) }, margins: { top: 70, bottom: 70, left: 80, right: 80 }, children: [p([r(`${count}`, { bold: true, size: 18, color })], { alignment: AlignmentType.CENTER })] }),
      new TableCell({ width: { size: sumCols[2], type: WidthType.DXA }, shading: { type: "clear", fill: bg }, borders: { top: border(color), bottom: border(color), left: border(color), right: border(color) }, margins: { top: 70, bottom: 70, left: 80, right: 80 }, children: [p([r(`${pct}%`, { bold: true, size: 18, color })], { alignment: AlignmentType.CENTER })] }),
      new TableCell({ width: { size: sumCols[3], type: WidthType.DXA }, borders: { top: border(), bottom: border(), left: border(), right: border() }, margins: { top: 70, bottom: 70, left: 100, right: 100 }, children: [p([r(desc, { size: 18 })])] }),
    ]});
  });

  return new Table({
    width: { size: 8600, type: WidthType.DXA },
    columnWidths: sumCols,
    rows: [sumHeader, ...sumRows],
  });
}

// ── Where did time go (stage breakdown) ──────────────────────────────────────
function timeBreakdownTable(stageAnalysis) {
  const DEFAULT_MEDIANS = {
    todo: 1.0, in_progress: 3.0, code_review: 2.0, qa: 2.5, deployment: 1.0
  };
  const STATUS_LABEL = (stage, delayVsMedian) => {
    if (stage === "deployment" && delayVsMedian <= 0) return { text: "fast",       color: GREEN,  bg: LGREEN };
    if (delayVsMedian > 1.5)  return { text: "bottleneck", color: RED,   bg: LRED   };
    if (delayVsMedian > 0.3)  return { text: "slow",       color: AMBER, bg: LAMBER };
    return                           { text: "fine",        color: GREEN, bg: LGREEN };
  };

  const cols = [2200, 1400, 1400, 1400, 2400];
  const hRow = new TableRow({
    children: ["Stage", "Avg Days", "Expected", "Delta", "Status"].map((h, i) =>
      new TableCell({
        width: { size: cols[i], type: WidthType.DXA },
        shading: { type: "clear", fill: NAVY },
        borders: { top: border(NAVY), bottom: border(NAVY), left: border(NAVY), right: border(NAVY) },
        margins: { top: 70, bottom: 70, left: 100, right: 100 },
        children: [p([r(h, { bold: true, size: 18, color: WHITE })])]
      })
    )
  });

  const dRows = stageAnalysis.map(s => {
    // Use norm_stage for baseline lookup — raw names like "ready for qa" won't match
    const expected = DEFAULT_MEDIANS[s.norm_stage] || DEFAULT_MEDIANS[s.stage] || 2.0;
    const delta    = s.median_days - expected;
    // Use precomputed delay_vs_median from Python for status (more accurate)
    const status   = STATUS_LABEL(s.stage, s.delay_vs_median !== undefined ? s.delay_vs_median : delta);
    const deltaStr = delta > 0 ? `+${delta.toFixed(1)}d` : `${delta.toFixed(1)}d`;

    return new TableRow({ children: [
      new TableCell({ width: { size: cols[0], type: WidthType.DXA }, borders: { top: border(), bottom: border(), left: border(), right: border() }, margins: { top: 65, bottom: 65, left: 100, right: 100 }, children: [p([r(s.stage.replace(/_/g," "), { bold: true, size: 18 })])] }),
      new TableCell({ width: { size: cols[1], type: WidthType.DXA }, borders: { top: border(), bottom: border(), left: border(), right: border() }, margins: { top: 65, bottom: 65, left: 80, right: 80 }, children: [p([r(`${s.avg_days}d`, { size: 18 })], { alignment: AlignmentType.CENTER })] }),
      new TableCell({ width: { size: cols[2], type: WidthType.DXA }, borders: { top: border(), bottom: border(), left: border(), right: border() }, margins: { top: 65, bottom: 65, left: 80, right: 80 }, children: [p([r(`${expected}d`, { size: 18, color: LGRAY })], { alignment: AlignmentType.CENTER })] }),
      new TableCell({ width: { size: cols[3], type: WidthType.DXA }, borders: { top: border(), bottom: border(), left: border(), right: border() }, margins: { top: 65, bottom: 65, left: 80, right: 80 }, children: [p([r(deltaStr, { bold: true, size: 18, color: delta > 0 ? RED : GREEN })], { alignment: AlignmentType.CENTER })] }),
      new TableCell({ width: { size: cols[4], type: WidthType.DXA }, shading: { type: "clear", fill: status.bg }, borders: { top: border(status.color), bottom: border(status.color), left: border(status.color), right: border(status.color) }, margins: { top: 65, bottom: 65, left: 100, right: 100 }, children: [p([r(status.text.toUpperCase(), { bold: true, size: 16, color: status.color })], { alignment: AlignmentType.CENTER })] }),
    ]});
  });

  return new Table({ width: { size: 8800, type: WidthType.DXA }, columnWidths: cols, rows: [hRow, ...dRows] });
}

// ── Three column summary ──────────────────────────────────────────────────────
function threeColumnSummary(wentWell, needsAttention, actions) {
  const colW = 3000;
  return new Table({
    width: { size: 9000, type: WidthType.DXA },
    columnWidths: [colW, colW, colW],
    rows: [
      // Header row
      new TableRow({
        children: [
          { text: "What went well", color: GREEN, bg: LGREEN },
          { text: "Needs attention", color: AMBER, bg: LAMBER },
          { text: `Suggested actions for next sprint`, color: BLUE, bg: LBLUE },
        ].map(({ text, color, bg }) => new TableCell({
          width: { size: colW, type: WidthType.DXA },
          shading: { type: "clear", fill: bg },
          borders: { top: border(color), bottom: border(color), left: border(color), right: border(color) },
          margins: { top: 80, bottom: 80, left: 100, right: 100 },
          children: [p([r(text, { bold: true, size: 18, color })])]
        }))
      }),
      // Content row
      new TableRow({
        children: [
          { items: wentWell,      color: GREEN, bg: LGREEN },
          { items: needsAttention, color: AMBER, bg: LAMBER },
          { items: actions,       color: BLUE,  bg: LBLUE  },
        ].map(({ items, color, bg }) => new TableCell({
          width: { size: colW, type: WidthType.DXA },
          shading: { type: "clear", fill: bg },
          borders: { top: border(color), bottom: border(color), left: border(color), right: border(color) },
          margins: { top: 80, bottom: 100, left: 100, right: 100 },
          children: items.map(item => new Paragraph({
            children: [
              r("— ", { size: 18, color }),
              r(item, { size: 18 }),
            ],
            spacing: { before: 60, after: 60 },
          }))
        }))
      })
    ]
  });
}

// ── Scope creep table ─────────────────────────────────────────────────────────
function scopeCreepTable(items) {
  if (!items || items.length === 0) return null;
  const cols = [1400, 3000, 1200, 1400, 1400];
  const hRow = new TableRow({
    children: ["Issue", "Title", "Type", "Added Late", "Delivered"].map((h, i) =>
      new TableCell({ width: { size: cols[i], type: WidthType.DXA }, shading: { type: "clear", fill: AMBER }, borders: { top: border(AMBER), bottom: border(AMBER), left: border(AMBER), right: border(AMBER) }, margins: { top: 70, bottom: 70, left: 100, right: 100 }, children: [p([r(h, { bold: true, size: 18, color: WHITE })])] })
    )
  });
  const dRows = items.map(item => new TableRow({ children: [
    new TableCell({ width: { size: cols[0], type: WidthType.DXA }, borders: { top: border(), bottom: border(), left: border(), right: border() }, margins: { top: 60, bottom: 60, left: 100, right: 100 }, children: [p([r(item.issue_id, { bold: true, size: 18 })])] }),
    new TableCell({ width: { size: cols[1], type: WidthType.DXA }, borders: { top: border(), bottom: border(), left: border(), right: border() }, margins: { top: 60, bottom: 60, left: 100, right: 100 }, children: [p([r(item.title.substring(0,45), { size: 18 })])] }),
    new TableCell({ width: { size: cols[2], type: WidthType.DXA }, borders: { top: border(), bottom: border(), left: border(), right: border() }, margins: { top: 60, bottom: 60, left: 100, right: 100 }, children: [p([r(item.type, { size: 18 })])] }),
    new TableCell({ width: { size: cols[3], type: WidthType.DXA }, borders: { top: border(), bottom: border(), left: border(), right: border() }, margins: { top: 60, bottom: 60, left: 100, right: 100 }, children: [p([r(`+${item.days_late}d`, { bold: true, size: 18, color: AMBER })], { alignment: AlignmentType.CENTER })] }),
    new TableCell({ width: { size: cols[4], type: WidthType.DXA }, shading: { type: "clear", fill: item.delivered ? LGREEN : LRED }, borders: { top: border(), bottom: border(), left: border(), right: border() }, margins: { top: 60, bottom: 60, left: 100, right: 100 }, children: [p([r(item.delivered ? "Yes" : "No", { bold: true, size: 18, color: item.delivered ? GREEN : RED })], { alignment: AlignmentType.CENTER })] }),
  ]}));
  return new Table({ width: { size: 8400, type: WidthType.DXA }, columnWidths: cols, rows: [hRow, ...dRows] });
}

// ── Hygiene gauge ─────────────────────────────────────────────────────────────
function hygieneGauge(score, grade) {
  const color = score >= 90 ? GREEN : score >= 75 ? AMBER : RED;
  const bg    = score >= 90 ? LGREEN : score >= 75 ? LAMBER : LRED;
  return new Table({
    width: { size: 2800, type: WidthType.DXA },
    columnWidths: [2800],
    rows: [new TableRow({ children: [new TableCell({
      width: { size: 2800, type: WidthType.DXA },
      shading: { type: "clear", fill: bg },
      borders: { top: border(color), bottom: border(color), left: border(color), right: border(color) },
      margins: { top: 100, bottom: 100, left: 120, right: 120 },
      children: [
        p([r(`${score}/100`, { bold: true, size: 44, color })], { alignment: AlignmentType.CENTER }),
        p([r("Hygiene Score", { size: 17, color: MGRAY })], { alignment: AlignmentType.CENTER }),
        p([r(grade, { bold: true, size: 20, color })], { alignment: AlignmentType.CENTER }),
      ]
    })]})]
  });
}

// ── Build the full report ─────────────────────────────────────────────────────
function buildReport(sprint) {
  const dr = sprint.delivery_rate_pct;
  const drColor = dr >= 75 ? GREEN : dr >= 60 ? AMBER : RED;
  const drBg    = dr >= 75 ? LGREEN : dr >= 60 ? LAMBER : LRED;

  const rcSummary      = sprint.root_cause_summary     || {};
  const flagged        = sprint.flagged_with_causes     || [];
  const stageAnalysis  = sprint.stage_analysis          || [];
  const llmAnalysis    = sprint.llm_analysis             || {};
  const scopeCreep     = sprint.scope_creep_issues      || [];
  const hygScore       = sprint.hygiene_score           || 0;
  const hygGrade       = sprint.hygiene_grade           || "Unknown";
  const hygIssues      = sprint.hygiene_issues          || [];
  const missed         = sprint.missed_items            || [];
  const recs           = sprint.recommendations        || [];

  // ── Dynamic sprint summary ────────────────────────────────────────────────
  // What went well — data driven, only show if condition is true
  const wentWell = [];
  const needsAttn = [];
  const actions = [];

  if (dr >= 75) wentWell.push(`${dr}% delivery rate — above target`);
  if (hygScore >= 75) wentWell.push(`Hygiene score ${hygScore}/100 — tickets updated on time`);
  if (scopeCreep.length === 0) wentWell.push("No scope creep — sprint scope was locked");
  const topGoodStage = stageAnalysis.find(s => !s.is_bottleneck && s.delay_vs_median < -0.5);
  if (topGoodStage) wentWell.push(`${topGoodStage.stage.replace(/_/g," ")} stage running ahead of schedule`);
  const rcKeys = Object.keys(rcSummary);
  if (rcKeys.length > 0 && rcSummary[rcKeys[0]] > 0) {
    const bestRc = rcKeys.find(k => rcSummary[k] < 3);
    if (bestRc) wentWell.push(`${bestRc.replace(/_/g," ")} issues are rare — only ${rcSummary[bestRc]} this sprint`);
  }
  if (wentWell.length === 0) wentWell.push("Team completed the sprint");

  if (dr < 70) needsAttn.push(`${dr}% delivery rate is below 70% target`);
  if (hygScore < 75) needsAttn.push(`Hygiene score ${hygScore}/100 — stale ticket updates detected`);
  if (scopeCreep.length > 0) needsAttn.push(`${scopeCreep.length} tickets added after sprint start`);
  const bottleneck = stageAnalysis.find(s => s.is_bottleneck);
  if (bottleneck) {
    const expectedDays = (bottleneck.median_days - bottleneck.delay_vs_median).toFixed(1);
    needsAttn.push(`${bottleneck.stage.replace(/_/g," ")} is the primary bottleneck (${bottleneck.median_days}d vs ${expectedDays}d expected)`);
  }
  if (missed.length > 0) needsAttn.push(`${missed.length} tickets carried over`);
  if (needsAttn.length === 0) needsAttn.push("Nothing critical this sprint");

  // Actions — use LLM-generated if available, fallback to rule-based
  const llmActions = llmAnalysis.next_sprint_actions || [];
  if (llmActions.length > 0) {
    llmActions.slice(0, 4).forEach(a => actions.push(a.substring(0, 90)));
  } else {
    recs.slice(0, 4).forEach(r => actions.push(r.substring(0, 80)));
  }
  if (actions.length === 0) actions.push("Continue current practices next sprint");

  // ── Dynamic LLM insight boxes ─────────────────────────────────────────────
  // Build only the boxes that have real content
  const insightBoxes = [];

  // Box 1 — Bottleneck WHY (always show if bottleneck exists)
  if (bottleneck && llmAnalysis.bottleneck_why) {
    insightBoxes.push({
      title: `Why is ${bottleneck.stage.replace(/_/g," ")} slow?`,
      text:  llmAnalysis.bottleneck_why,
      color: RED, bg: LRED,
    });
  }

  // Box 2 — Delivery WHY (always show)
  if (llmAnalysis.delivery_why) {
    insightBoxes.push({
      title: `Why is delivery at ${dr}%?`,
      text:  llmAnalysis.delivery_why,
      color: AMBER, bg: LAMBER,
    });
  }

  // Box 3 — Assignee insight (only if flagged assignees exist)
  if (llmAnalysis.assignee_insight && flagged.length > 0) {
    insightBoxes.push({
      title: "Assignee patterns",
      text:  llmAnalysis.assignee_insight,
      color: PURPLE, bg: LPURP,
    });
  }

  // Box 4 — Scope creep insight (only if scope creep exists)
  if (llmAnalysis.scope_creep_insight && scopeCreep.length > 0) {
    insightBoxes.push({
      title: `Why were ${scopeCreep.length} tickets added mid-sprint?`,
      text:  llmAnalysis.scope_creep_insight,
      color: BLUE, bg: LBLUE,
    });
  } else if (llmAnalysis.scope_creep_insight && hygScore < 60) {
    // If no scope creep but hygiene is bad, show hygiene insight instead
    insightBoxes.push({
      title: "Why is hygiene score low?",
      text:  llmAnalysis.scope_creep_insight,
      color: BLUE, bg: LBLUE,
    });
  }

  // Build insight table rows (2 boxes per row, dynamic)
  const insightRows = [];
  for (let i = 0; i < insightBoxes.length; i += 2) {
    const left  = insightBoxes[i];
    const right = insightBoxes[i + 1];
    const cells = [left, right || null].filter(Boolean).map(box =>
      new TableCell({
        width: { size: right ? 4500 : 9000, type: WidthType.DXA },
        shading: { type: "clear", fill: box.bg },
        borders: { top: border(box.color), bottom: border(box.color), left: border(box.color), right: border(box.color) },
        margins: { top: 100, bottom: 100, left: 120, right: 120 },
        children: [
          p([r(box.title, { bold: true, size: 18, color: box.color })], { spacing: { before: 0, after: 60 } }),
          p([r(box.text,  { size: 18 })]),
        ]
      })
    );
    insightRows.push(new TableRow({ children: cells }));
  }

  const insightTable = insightRows.length > 0
    ? new Table({ width: { size: 9000, type: WidthType.DXA }, columnWidths: [4500, 4500], rows: insightRows })
    : null;

  const rcTable        = Object.keys(rcSummary).length > 0 ? rootCauseTable(flagged, rcSummary) : null;
  const stageTable_el  = stageAnalysis.length > 0 ? timeBreakdownTable(stageAnalysis) : null;
  const scopeTable_el  = scopeCreep.length > 0 ? scopeCreepTable(scopeCreep) : null;
  const hygGauge_el    = hygieneGauge(hygScore, hygGrade);
  const threeCol_el    = threeColumnSummary(wentWell, needsAttn, actions);
  return [
    // ── HEADER ───────────────────────────────────────────────────────────────
    p([r(sprint.sprint_id.replace("_", " ").toUpperCase(), { bold: true, size: 44, color: NAVY })], { spacing: { before: 0, after: 40 } }),
    p([r(`Sprint Retrospective Report  |  ${sprint.sprint_start} to ${sprint.sprint_end}`, { size: 20, color: MGRAY })], { spacing: { before: 0, after: 30 } }),
    p([r(`Delivery rate: ${dr}%  ·  Hygiene: ${hygScore}/100  ·  Scope creep: ${scopeCreep.length} tickets  ·  Carryover: ${missed.length} tickets`, { size: 18, color: LGRAY })], { spacing: { before: 0, after: 40 } }),
    p([], { border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: NAVY, space: 1 } }, spacing: { before: 0, after: 0 } }),
    blank(120),

    // ── 01 SPRINT SCORECARD ───────────────────────────────────────────────────
    sectionLabel(1, "Sprint scorecard", "Jira"),
    blank(60),
    scorecardRow([
      { label: "Delivery rate",    value: `${dr}%`,                         sub: `${sprint.total_delivered}/${sprint.total_committed} tickets`, color: drColor, bg: drBg },
      { label: "Story points",     value: `${sprint.sp_delivered}`,         sub: `of ${sprint.sp_committed} committed`,  color: NAVY,    bg: LBLUE },
      { label: "Hygiene score",    value: `${hygScore}/100`,                sub: hygGrade,
        color: hygScore >= 90 ? GREEN : hygScore >= 75 ? AMBER : RED,
        bg:    hygScore >= 90 ? LGREEN : hygScore >= 75 ? LAMBER : LRED },
      { label: "Scope creep",      value: `${scopeCreep.length}`,           sub: "tickets added late",
        color: scopeCreep.length > 2 ? RED : scopeCreep.length > 0 ? AMBER : GREEN,
        bg:    scopeCreep.length > 2 ? LRED : scopeCreep.length > 0 ? LAMBER : LGREEN },
      { label: "Carryover",        value: `${missed.length}`,               sub: "rolled to next sprint",
        color: missed.length > 3 ? RED : missed.length > 0 ? AMBER : GREEN,
        bg:    missed.length > 3 ? LRED : missed.length > 0 ? LAMBER : LGREEN },
    ]),
    blank(100),

    // ── 02 ROOT CAUSE ANALYSIS (PAGE 1) ──────────────────────────────────────
    sectionLabel(2, "Root cause analysis", "AI"),
    body("Each delayed ticket was classified by the reasoning engine based on 12 structured signals derived from the sprint data. The table below shows why delays happened this sprint."),
    blank(60),
    ...(rcTable ? [rcTable] : [body("No delayed issues detected this sprint.")]),
    blank(100),

    // ── 03 WHERE DID TIME GO ──────────────────────────────────────────────────
    sectionLabel(3, "Where did our time go?", "Jira"),
    body("Once a ticket was created, here is where the time was actually spent. Stages marked Bottleneck are running more than 1.5 days over expected median."),
    blank(60),
    ...(stageTable_el ? [stageTable_el] : [body("No stage data available.")]),
    blank(100),

    // ── 04 SCOPE CREEP ────────────────────────────────────────────────────────
    sectionLabel(4, "Scope creep detection", "Jira"),
    body(`${scopeCreep.length === 0
      ? "No tickets were added after the sprint started. Sprint scope was locked — good discipline."
      : `${scopeCreep.length} ticket(s) were added to this sprint after the start date. These are a common cause of carryover.`}`),
    blank(60),
    ...(scopeTable_el ? [scopeTable_el] : []),
    blank(100),

    // ── 05 HYGIENE SCORE ──────────────────────────────────────────────────────
    sectionLabel(5, "Hygiene score", "Jira"),
    body("Measures whether tickets are updated promptly as work progresses. Stale states and batch updates are flagged below. Score deducts for open states, suspiciously round durations, and very long stage times."),
    blank(60),
    hygGauge_el,
    blank(80),
    ...(hygIssues.length > 0 ? [
      body(`${hygIssues.length} ticket(s) with hygiene issues:`),
      blank(40),
      ...hygIssues.slice(0, 6).map(item => new Paragraph({
        numbering: { reference: "bullets", level: 0 },
        spacing: { before: 30, after: 50 },
        children: [
          r(`${item.issue_id}`, { bold: true, size: 21 }),
          r(` (${item.state}) — ${item.issue}`, { size: 21 }),
        ]
      }))
    ] : [body("No hygiene issues detected this sprint.")]),
    blank(100),

    // ── 06 AI PATTERN ANALYSIS ───────────────────────────────────────────────
    sectionLabel(6, "AI pattern analysis", "AI"),
    blank(60),
    // Pattern summary — the "yellow box" — only show if LLM ran
    ...(llmAnalysis.pattern_summary ? [
      new Table({
        width: { size: 9000, type: WidthType.DXA },
        columnWidths: [9000],
        rows: [new TableRow({ children: [new TableCell({
          width: { size: 9000, type: WidthType.DXA },
          shading: { type: "clear", fill: LNAVY },
          borders: { top: border(NAVY), bottom: border(NAVY), left: border(NAVY), right: border(NAVY) },
          margins: { top: 120, bottom: 120, left: 160, right: 160 },
          children: [
            p([r("AI PATTERN SUMMARY", { bold: true, size: 17, color: NAVY })], { spacing: { before: 0, after: 60 } }),
            p([r(llmAnalysis.pattern_summary, { size: 21 })]),
          ]
        })]})]
      }),
      blank(80),
      // Dynamic insight boxes — only rendered if LLM returned content
      ...(insightTable ? [insightTable] : []),
    ] : [
      body("LLM analysis not available. Set ANTHROPIC_API_KEY environment variable and rerun."),
    ]),
    blank(100),

    // ── 07 SPRINT SUMMARY ─────────────────────────────────────────────────────
    sectionLabel(7, "Sprint summary", "AI"),
    blank(60),
    threeCol_el,
    blank(120),

    // ── FOOTER ────────────────────────────────────────────────────────────────
    p([r(`Signals AI Sprint Analytics Engine  |  ${sprint.sprint_id}  |  Generated automatically from Jira data`, { size: 16, color: LGRAY, italics: true })], {
      alignment: AlignmentType.CENTER,
      spacing: { before: 40, after: 0 }
    }),
  ];
}

// ── Main ──────────────────────────────────────────────────────────────────────
const sprints = JSON.parse(fs.readFileSync("data/single_sprint_data.json", "utf8"));

const allChildren = [];
sprints.forEach((sprint, i) => {
  if (i > 0) allChildren.push(new Paragraph({ children: [new PageBreak()] }));
  allChildren.push(...buildReport(sprint));
});

const doc = new Document({
  numbering: {
    config: [{
      reference: "bullets",
      levels: [{
        level: 0, format: "bullet", text: "\u2022",
        alignment: AlignmentType.LEFT,
        style: {
          run: { font: "Calibri", size: 21 },
          paragraph: { indent: { left: 440, hanging: 280 } }
        }
      }]
    }]
  },
  styles: { default: { document: { run: { font: "Calibri", size: 21, color: DGRAY } } } },
  sections: [{
    properties: {
      page: {
        size: { width: 12240, height: 15840 },
        margin: { top: 1260, right: 1260, bottom: 1260, left: 1260 }
      }
    },
    children: allChildren,
  }]
});

const outputPath = `data/sprint_retrospective_${sprints.map(s => s.sprint_id).join("_")}.docx`;
Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync(outputPath, buf);
  console.log(`Report saved to ${outputPath}`);
});
