const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  AlignmentType, BorderStyle, WidthType, PageBreak
} = require('docx');
const fs = require('fs');

// ── Colours ───────────────────────────────────────────────────────────────────
const NAVY  = "1B3A6B"; const GREEN  = "15803D"; const AMBER = "B45309";
const RED   = "B91C1C"; const BLUE   = "1D4ED8"; const PURPLE = "6B21A8";
const DGRAY = "1E293B"; const MGRAY  = "64748B"; const LGRAY = "94A3B8";
const RULE  = "CBD5E1"; const WHITE  = "FFFFFF";
const LBLUE = "EEF4FF"; const LGREEN = "F0FDF4"; const LAMBER = "FFFBEB";
const LRED  = "FEF2F2"; const LPURP  = "FAF5FF";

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
function body(text) {
  return new Paragraph({
    children: [r(text, { size: 21 })],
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

// ── Scorecard row ─────────────────────────────────────────────────────────────
function scorecardRow(metrics) {
  const colW = Math.floor(9200 / metrics.length);
  return new Table({
    width: { size: 9200, type: WidthType.DXA },
    columnWidths: metrics.map(() => colW),
    rows: [new TableRow({
      children: metrics.map(m => new TableCell({
        width: { size: colW, type: WidthType.DXA },
        shading: { type: "clear", fill: m.bg || LBLUE },
        borders: { top: border(m.color||NAVY), bottom: border(m.color||NAVY), left: border(m.color||NAVY), right: border(m.color||NAVY) },
        margins: { top: 100, bottom: 100, left: 100, right: 100 },
        children: [
          p([r(m.value, { bold: true, size: 40, color: m.color||NAVY })], { alignment: AlignmentType.CENTER }),
          p([r(m.label, { size: 17, color: MGRAY })], { alignment: AlignmentType.CENTER }),
          p([r(m.sub||"", { size: 15, color: LGRAY })], { alignment: AlignmentType.CENTER }),
        ]
      }))
    })]
  });
}

// ── Root cause summary table ──────────────────────────────────────────────────
function rootCauseTable(rcSummary) {
  if (!rcSummary || Object.keys(rcSummary).length === 0) return null;
  const RC_COLORS = { assignee_overloaded: RED, scope_creep: AMBER, late_handoff: BLUE, dependency_delay: PURPLE, hygiene_issue: GREEN };
  const RC_DESC   = {
    assignee_overloaded: "Assignee working on too many tickets simultaneously during delay",
    scope_creep:         "New tickets added to sprint after start date overloaded capacity",
    late_handoff:        "Previous workflow stage took longer than baseline before handoff",
    dependency_delay:    "External blocker or dependency prevented progress on ticket",
    hygiene_issue:       "Ticket state not updated promptly — delay may be a tracking issue",
  };
  const RC_BG = { assignee_overloaded: LRED, scope_creep: LAMBER, late_handoff: LBLUE, dependency_delay: LPURP, hygiene_issue: LGREEN };

  const total  = Object.values(rcSummary).reduce((a,b) => a+b, 0);
  const sorted = Object.entries(rcSummary).sort(([,a],[,b]) => b-a);
  const cols   = [2600, 700, 700, 4600];

  const hRow = new TableRow({
    children: ["Root Cause","Issues","Share","What it means"].map((h,i) =>
      new TableCell({ width:{size:cols[i],type:WidthType.DXA}, shading:{type:"clear",fill:NAVY}, borders:{top:border(NAVY),bottom:border(NAVY),left:border(NAVY),right:border(NAVY)}, margins:{top:70,bottom:70,left:100,right:100}, children:[p([r(h,{bold:true,size:18,color:WHITE})])] })
    )
  });
  const dRows = sorted.map(([cause,count]) => {
    const pct   = Math.round(count/total*100);
    const color = RC_COLORS[cause]||MGRAY;
    const bg    = RC_BG[cause]||"F8FAFC";
    const label = cause.replace(/_/g," ").replace(/\b\w/g,c=>c.toUpperCase());
    return new TableRow({ children: [
      new TableCell({ width:{size:cols[0],type:WidthType.DXA}, shading:{type:"clear",fill:bg}, borders:{top:border(color),bottom:border(color),left:border(color),right:border(color)}, margins:{top:70,bottom:70,left:100,right:100}, children:[p([r(label,{bold:true,size:18,color})])] }),
      new TableCell({ width:{size:cols[1],type:WidthType.DXA}, shading:{type:"clear",fill:bg}, borders:{top:border(color),bottom:border(color),left:border(color),right:border(color)}, margins:{top:70,bottom:70,left:80,right:80}, children:[p([r(`${count}`,{bold:true,size:18,color})],{alignment:AlignmentType.CENTER})] }),
      new TableCell({ width:{size:cols[2],type:WidthType.DXA}, shading:{type:"clear",fill:bg}, borders:{top:border(color),bottom:border(color),left:border(color),right:border(color)}, margins:{top:70,bottom:70,left:80,right:80}, children:[p([r(`${pct}%`,{bold:true,size:18,color})],{alignment:AlignmentType.CENTER})] }),
      new TableCell({ width:{size:cols[3],type:WidthType.DXA}, borders:{top:border(),bottom:border(),left:border(),right:border()}, margins:{top:70,bottom:70,left:100,right:100}, children:[p([r(RC_DESC[cause]||"",{size:18})])] }),
    ]});
  });
  return new Table({ width:{size:8600,type:WidthType.DXA}, columnWidths:cols, rows:[hRow,...dRows] });
}

// ── Sprint delivery table ─────────────────────────────────────────────────────
function sprintDeliveryTable(rates) {
  const cols = [1400, 1800, 2200, 3000];
  const hRow = new TableRow({
    children: ["Sprint","Delivery Rate","Story Points (Del/Com)","Status"].map((h,i) =>
      new TableCell({ width:{size:cols[i],type:WidthType.DXA}, shading:{type:"clear",fill:NAVY}, borders:{top:border(NAVY),bottom:border(NAVY),left:border(NAVY),right:border(NAVY)}, margins:{top:70,bottom:70,left:100,right:100}, children:[p([r(h,{bold:true,size:18,color:WHITE})])] })
    )
  });
  const dRows = rates.map(v => {
    const dr    = v.delivery_rate_pct;
    const color = dr >= 75 ? GREEN : dr >= 60 ? AMBER : RED;
    const bg    = dr >= 75 ? LGREEN : dr >= 60 ? LAMBER : LRED;
    const label = dr >= 75 ? "On Track" : dr >= 60 ? "Below Target" : "At Risk";
    return new TableRow({ children: [
      new TableCell({ width:{size:cols[0],type:WidthType.DXA}, borders:{top:border(),bottom:border(),left:border(),right:border()}, margins:{top:60,bottom:60,left:100,right:100}, children:[p([r(v.sprint_id,{bold:true,size:18})])] }),
      new TableCell({ width:{size:cols[1],type:WidthType.DXA}, borders:{top:border(),bottom:border(),left:border(),right:border()}, margins:{top:60,bottom:60,left:100,right:100}, children:[p([r(`${dr}%`,{bold:true,size:18,color})],{alignment:AlignmentType.CENTER})] }),
      new TableCell({ width:{size:cols[2],type:WidthType.DXA}, borders:{top:border(),bottom:border(),left:border(),right:border()}, margins:{top:60,bottom:60,left:100,right:100}, children:[p([r(`${v.story_points_delivered} / ${v.story_points_committed}`,{size:18})],{alignment:AlignmentType.CENTER})] }),
      new TableCell({ width:{size:cols[3],type:WidthType.DXA}, shading:{type:"clear",fill:bg}, borders:{top:border(color),bottom:border(color),left:border(color),right:border(color)}, margins:{top:60,bottom:60,left:100,right:100}, children:[p([r(label,{bold:true,size:17,color})],{alignment:AlignmentType.CENTER})] }),
    ]});
  });
  return new Table({ width:{size:8400,type:WidthType.DXA}, columnWidths:cols, rows:[hRow,...dRows] });
}

// ── Bottleneck table ──────────────────────────────────────────────────────────
function bottleneckTable(bottlenecks) {
  const cols = [2200, 1600, 1600, 2200];
  const hRow = new TableRow({
    children: ["Stage","Sprints Affected","Frequency","Severity"].map((h,i) =>
      new TableCell({ width:{size:cols[i],type:WidthType.DXA}, shading:{type:"clear",fill:NAVY}, borders:{top:border(NAVY),bottom:border(NAVY),left:border(NAVY),right:border(NAVY)}, margins:{top:70,bottom:70,left:100,right:100}, children:[p([r(h,{bold:true,size:18,color:WHITE})])] })
    )
  });
  const dRows = bottlenecks.map(b => {
    const sevColor = b.severity==="systemic" ? RED : b.severity==="recurring" ? AMBER : GREEN;
    const sevBg    = b.severity==="systemic" ? LRED : b.severity==="recurring" ? LAMBER : LGREEN;
    return new TableRow({ children: [
      new TableCell({ width:{size:cols[0],type:WidthType.DXA}, borders:{top:border(),bottom:border(),left:border(),right:border()}, margins:{top:65,bottom:65,left:100,right:100}, children:[p([r(b.state.replace(/_/g," ").toUpperCase(),{bold:true,size:18})])] }),
      new TableCell({ width:{size:cols[1],type:WidthType.DXA}, borders:{top:border(),bottom:border(),left:border(),right:border()}, margins:{top:65,bottom:65,left:100,right:100}, children:[p([r(`${b.sprints_affected} of ${b.out_of}`,{size:18})],{alignment:AlignmentType.CENTER})] }),
      new TableCell({ width:{size:cols[2],type:WidthType.DXA}, borders:{top:border(),bottom:border(),left:border(),right:border()}, margins:{top:65,bottom:65,left:100,right:100}, children:[p([r(`${b.frequency_pct}%`,{size:18})],{alignment:AlignmentType.CENTER})] }),
      new TableCell({ width:{size:cols[3],type:WidthType.DXA}, shading:{type:"clear",fill:sevBg}, borders:{top:border(sevColor),bottom:border(sevColor),left:border(sevColor),right:border(sevColor)}, margins:{top:65,bottom:65,left:100,right:100}, children:[p([r(b.severity.toUpperCase(),{bold:true,size:17,color:sevColor})],{alignment:AlignmentType.CENTER})] }),
    ]});
  });
  return new Table({ width:{size:7600,type:WidthType.DXA}, columnWidths:cols, rows:[hRow,...dRows] });
}

// ── Miss rate table ───────────────────────────────────────────────────────────
function missRateTable(byType) {
  const cols = [2000, 1600, 1400, 1800, 2400];
  const hRow = new TableRow({
    children: ["Issue Type","Committed","Missed","Miss Rate","Trend"].map((h,i) =>
      new TableCell({ width:{size:cols[i],type:WidthType.DXA}, shading:{type:"clear",fill:NAVY}, borders:{top:border(NAVY),bottom:border(NAVY),left:border(NAVY),right:border(NAVY)}, margins:{top:70,bottom:70,left:100,right:100}, children:[p([r(h,{bold:true,size:18,color:WHITE})])] })
    )
  });
  const dRows = Object.entries(byType).map(([type,v]) => {
    const mr    = v.miss_rate_pct;
    const color = mr >= 40 ? RED : mr >= 25 ? AMBER : GREEN;
    const label = mr >= 40 ? "Needs attention" : mr >= 25 ? "Monitor" : "Healthy";
    return new TableRow({ children: [
      new TableCell({ width:{size:cols[0],type:WidthType.DXA}, borders:{top:border(),bottom:border(),left:border(),right:border()}, margins:{top:65,bottom:65,left:100,right:100}, children:[p([r(type.charAt(0).toUpperCase()+type.slice(1),{bold:true,size:18})])] }),
      new TableCell({ width:{size:cols[1],type:WidthType.DXA}, borders:{top:border(),bottom:border(),left:border(),right:border()}, margins:{top:65,bottom:65,left:100,right:100}, children:[p([r(`${v.committed}`,{size:18})],{alignment:AlignmentType.CENTER})] }),
      new TableCell({ width:{size:cols[2],type:WidthType.DXA}, borders:{top:border(),bottom:border(),left:border(),right:border()}, margins:{top:65,bottom:65,left:100,right:100}, children:[p([r(`${v.missed}`,{size:18,color:RED})],{alignment:AlignmentType.CENTER})] }),
      new TableCell({ width:{size:cols[3],type:WidthType.DXA}, borders:{top:border(),bottom:border(),left:border(),right:border()}, margins:{top:65,bottom:65,left:100,right:100}, children:[p([r(`${mr}%`,{bold:true,size:18,color})],{alignment:AlignmentType.CENTER})] }),
      new TableCell({ width:{size:cols[4],type:WidthType.DXA}, shading:{type:"clear",fill:mr>=40?LRED:mr>=25?LAMBER:LGREEN}, borders:{top:border(color),bottom:border(color),left:border(color),right:border(color)}, margins:{top:65,bottom:65,left:100,right:100}, children:[p([r(label,{bold:true,size:17,color})],{alignment:AlignmentType.CENTER})] }),
    ]});
  });
  return new Table({ width:{size:9200,type:WidthType.DXA}, columnWidths:cols, rows:[hRow,...dRows] });
}

// ── Flagged issues detail ─────────────────────────────────────────────────────
function flaggedIssuesTable(sprintResults) {
  const flagged = [];
  for (const sprint of sprintResults) {
    for (const issue of (sprint.flagged_issues||[])) {
      if (issue.root_cause) {
        flagged.push({
          sprint_id:  sprint.sprint_id,
          issue_id:   issue.issue_id,
          assignee:   issue.assignee,
          state:      issue.state,
          duration:   issue.duration_days,
          expected:   issue.expected_days,
          severity:   issue.severity,
          root_cause: issue.root_cause,
          confidence: issue.root_cause_confidence,
        });
      }
    }
  }
  const top = flagged.sort((a,b) => {
    if (a.severity==="critical"&&b.severity!=="critical") return -1;
    if (b.severity==="critical"&&a.severity!=="critical") return  1;
    return b.duration - a.duration;
  }).slice(0,12);

  if (top.length===0) return null;
  const RC_COLORS = { assignee_overloaded:RED, scope_creep:AMBER, late_handoff:BLUE, dependency_delay:PURPLE, hygiene_issue:GREEN };
  const cols = [1300, 1400, 1200, 1400, 2000, 1900];
  const hRow = new TableRow({
    children: ["Sprint","Issue","Assignee","State","Root Cause","Over Expected"].map((h,i) =>
      new TableCell({ width:{size:cols[i],type:WidthType.DXA}, shading:{type:"clear",fill:NAVY}, borders:{top:border(NAVY),bottom:border(NAVY),left:border(NAVY),right:border(NAVY)}, margins:{top:70,bottom:70,left:80,right:80}, children:[p([r(h,{bold:true,size:17,color:WHITE})])] })
    )
  });
  const dRows = top.map(item => {
    const rcColor = RC_COLORS[item.root_cause]||MGRAY;
    const rcLabel = item.root_cause.replace(/_/g," ").replace(/\b\w/g,c=>c.toUpperCase());
    const overBy  = item.duration&&item.expected ? `+${(item.duration-item.expected).toFixed(1)}d (${item.duration}d vs ${item.expected}d)` : `${item.duration}d`;
    return new TableRow({ children: [
      new TableCell({ width:{size:cols[0],type:WidthType.DXA}, borders:{top:border(),bottom:border(),left:border(),right:border()}, margins:{top:55,bottom:55,left:80,right:80}, children:[p([r(item.sprint_id,{size:17})])] }),
      new TableCell({ width:{size:cols[1],type:WidthType.DXA}, borders:{top:border(),bottom:border(),left:border(),right:border()}, margins:{top:55,bottom:55,left:80,right:80}, children:[p([r(item.issue_id,{bold:true,size:17})])] }),
      new TableCell({ width:{size:cols[2],type:WidthType.DXA}, borders:{top:border(),bottom:border(),left:border(),right:border()}, margins:{top:55,bottom:55,left:80,right:80}, children:[p([r(item.assignee,{size:17})])] }),
      new TableCell({ width:{size:cols[3],type:WidthType.DXA}, borders:{top:border(),bottom:border(),left:border(),right:border()}, margins:{top:55,bottom:55,left:80,right:80}, children:[p([r(item.state,{size:17})])] }),
      new TableCell({ width:{size:cols[4],type:WidthType.DXA}, shading:{type:"clear",fill:"F8FAFC"}, borders:{top:border(rcColor),bottom:border(rcColor),left:border(rcColor),right:border(rcColor)}, margins:{top:55,bottom:55,left:80,right:80}, children:[p([r(rcLabel,{bold:true,size:17,color:rcColor})])] }),
      new TableCell({ width:{size:cols[5],type:WidthType.DXA}, borders:{top:border(),bottom:border(),left:border(),right:border()}, margins:{top:55,bottom:55,left:80,right:80}, children:[p([r(overBy,{size:17,color:RED})])] }),
    ]});
  });
  return new Table({ width:{size:9200,type:WidthType.DXA}, columnWidths:cols, rows:[hRow,...dRows] });
}

// ── Three column summary ──────────────────────────────────────────────────────
function threeColumnSummary(wentWell, needsAttention, actions) {
  const colW = 3000;
  return new Table({
    width: { size: 9000, type: WidthType.DXA },
    columnWidths: [colW, colW, colW],
    rows: [
      new TableRow({
        children: [
          { text:"What went well",    color:GREEN, bg:LGREEN },
          { text:"Needs attention",   color:AMBER, bg:LAMBER },
          { text:"Suggested actions", color:BLUE,  bg:LBLUE  },
        ].map(({text,color,bg}) => new TableCell({
          width:{size:colW,type:WidthType.DXA}, shading:{type:"clear",fill:bg},
          borders:{top:border(color),bottom:border(color),left:border(color),right:border(color)},
          margins:{top:80,bottom:80,left:100,right:100},
          children:[p([r(text,{bold:true,size:18,color})])]
        }))
      }),
      new TableRow({
        children: [
          { items:wentWell,       color:GREEN, bg:LGREEN },
          { items:needsAttention, color:AMBER, bg:LAMBER },
          { items:actions,        color:BLUE,  bg:LBLUE  },
        ].map(({items,color,bg}) => new TableCell({
          width:{size:colW,type:WidthType.DXA}, shading:{type:"clear",fill:bg},
          borders:{top:border(color),bottom:border(color),left:border(color),right:border(color)},
          margins:{top:80,bottom:100,left:100,right:100},
          children: items.map(item => new Paragraph({
            children:[r("— ",{size:18,color}),r(item,{size:18})],
            spacing:{before:60,after:60},
          }))
        }))
      })
    ]
  });
}

// ── Build report ──────────────────────────────────────────────────────────────
function buildReport(data) {
  const { patterns, sprint_results, team_name, date_range } = data;
  const rcSummary  = data.root_cause_summary || {};
  const avg        = patterns.avg_delivery_rate;
  const trend      = patterns.delivery_trend;
  const trendColor = trend==="improving" ? GREEN : trend==="declining" ? RED : AMBER;

  const deliveryRates = patterns.delivery_rates.map(d => {
    const sprint = sprint_results.find(s => s.sprint_id===d.sprint_id);
    return { ...d, delivery_rate_pct:sprint.delivery_rate_pct, story_points_committed:sprint.story_points_committed, story_points_delivered:sprint.story_points_delivered };
  });

  // Build recommendations
  const recs = [];
  const topB = patterns.systemic_bottlenecks[0];
  if (topB && topB.severity==="systemic") recs.push(`Address ${topB.state.replace(/_/g," ")} bottleneck — present in ${topB.sprints_affected} of ${topB.out_of} sprints. Review capacity before next sprint.`);
  const highMiss = Object.entries(patterns.miss_rate_by_type).sort(([,a],[,b])=>b.miss_rate_pct-a.miss_rate_pct)[0];
  if (highMiss && highMiss[1].miss_rate_pct>=30) recs.push(`${highMiss[0].charAt(0).toUpperCase()+highMiss[0].slice(1)}s have a ${highMiss[1].miss_rate_pct}% miss rate. Break down further or add estimation buffer.`);
  const flaggedA = patterns.assignee_patterns.find(a=>a.sprints_flagged>=patterns.total_sprints*0.4);
  if (flaggedA) recs.push(`${flaggedA.assignee} flagged in ${flaggedA.sprints_flagged}/${flaggedA.out_of} sprints. Review workload and rebalance assignments.`);
  if (avg<70) recs.push(`${avg}% avg delivery is below 70% target. Reduce committed scope by 15-20% next sprint.`);
  if (trend==="improving") recs.push(`Delivery trending up (${patterns.first_half_avg_rate}% → ${patterns.second_half_avg_rate}%). Continue current practices.`);
  if (trend==="declining") recs.push(`Delivery trending down (${patterns.first_half_avg_rate}% → ${patterns.second_half_avg_rate}%). Investigate what changed in the second half.`);

  // Three column content
  const wentWell = [
    avg>=75 ? `${avg}% avg delivery — above target` : null,
    trend==="improving" ? `Improving trend: ${patterns.first_half_avg_rate}% → ${patterns.second_half_avg_rate}%` : null,
    patterns.systemic_bottlenecks.filter(b=>b.severity==="isolated").length>0 ? "Some bottlenecks are isolated, not structural" : null,
    "Baselines established for all stages and issue types",
  ].filter(Boolean);

  const needsAttn = [
    avg<70 ? `${avg}% avg delivery is below 70% target` : null,
    trend==="declining" ? `Declining trend: ${patterns.first_half_avg_rate}% → ${patterns.second_half_avg_rate}%` : null,
    topB && topB.severity==="systemic" ? `${topB.state.replace(/_/g," ")} is a systemic bottleneck (${topB.frequency_pct}% of sprints)` : null,
    highMiss && highMiss[1].miss_rate_pct>=35 ? `${highMiss[0]}s have ${highMiss[1].miss_rate_pct}% miss rate` : null,
  ].filter(Boolean);

  if (wentWell.length===0) wentWell.push("Team completed all sprints in the window");
  if (needsAttn.length===0) needsAttn.push("No critical issues detected this period");

  const rcTable_el      = rootCauseTable(rcSummary);
  const flaggedTable_el = flaggedIssuesTable(sprint_results);

  return new Document({
    numbering: { config: [{ reference:"bullets", levels:[{ level:0, format:"bullet", text:"\u2022", alignment:AlignmentType.LEFT, style:{ run:{font:"Calibri",size:21}, paragraph:{indent:{left:440,hanging:280}} } }] }] },
    styles: { default: { document: { run: { font:"Calibri", size:21, color:DGRAY } } } },
    sections: [{
      properties: { page: { size:{width:12240,height:15840}, margin:{top:1260,right:1260,bottom:1260,left:1260} } },
      children: [

        // ── HEADER ──────────────────────────────────────────────────────────
        p([r(team_name,{bold:true,size:44,color:NAVY})],{spacing:{before:0,after:60}}),
        p([r(`Multi-Sprint Retrospective  |  ${date_range}`,{size:20,color:MGRAY})],{spacing:{before:0,after:30}}),
        p([r(`${patterns.total_sprints} sprints  ·  Avg delivery ${avg}%  ·  Trend ${trend}  ·  ${patterns.systemic_bottlenecks.filter(b=>b.severity==="systemic").length} systemic bottlenecks`,{size:18,color:LGRAY})],{spacing:{before:0,after:40}}),
        p([],{border:{bottom:{style:BorderStyle.SINGLE,size:6,color:NAVY,space:1}},spacing:{before:0,after:0}}),
        blank(140),

        // ── 01 SPRINT SCORECARD ──────────────────────────────────────────────
        sectionLabel(1,"Sprint scorecard","Jira"),
        blank(60),
        scorecardRow([
          {label:"Avg Delivery Rate", value:`${avg}%`,                          sub:"across all sprints",    color:avg>=75?GREEN:avg>=60?AMBER:RED, bg:avg>=75?LGREEN:avg>=60?LAMBER:LRED},
          {label:"Total Sprints",     value:`${patterns.total_sprints}`,         sub:"3 month window",         color:NAVY, bg:LBLUE},
          {label:"Delivery Trend",    value:trend.charAt(0).toUpperCase()+trend.slice(1), sub:`${patterns.first_half_avg_rate}% → ${patterns.second_half_avg_rate}%`, color:trendColor, bg:trend==="improving"?LGREEN:trend==="declining"?LRED:LAMBER},
          {label:"Systemic Issues",   value:`${patterns.systemic_bottlenecks.filter(b=>b.severity==="systemic").length}`, sub:"stages need attention", color:RED, bg:LRED},
        ]),
        blank(100),

        // ── 02 ROOT CAUSE ANALYSIS (PAGE 1) ──────────────────────────────────
        sectionLabel(2,"Root cause analysis","AI"),
        body(`Why delays happened across all ${patterns.total_sprints} sprints. Each flagged issue was classified by the reasoning engine based on 12 structured signals from the raw sprint data.`),
        blank(60),
        ...(rcTable_el ? [rcTable_el] : [body("No root cause data available.")]),
        blank(100),

        // ── 03 COMMITTED VS DELIVERED ─────────────────────────────────────────
        sectionLabel(3,"Committed vs delivered — all sprints","Jira"),
        body(`Delivery performance across all ${patterns.total_sprints} sprints. At Risk = below 60%. Below Target = 60–75%. On Track = above 75%.`),
        blank(60),
        sprintDeliveryTable(deliveryRates),
        blank(100),

        // ── 04 BOTTLENECK ANALYSIS ────────────────────────────────────────────
        sectionLabel(4,"Bottleneck analysis","Jira + AI"),
        body(`Workflow stages with repeated delays across the ${patterns.total_sprints} sprint window. Severity classified by AI model using frequency, trend direction, consecutive sprints, and miss correlation.`),
        blank(60),
        bottleneckTable(patterns.systemic_bottlenecks),
        blank(100),

        // ── 05 MISS RATE BY ISSUE TYPE ────────────────────────────────────────
        sectionLabel(5,"Miss rate by issue type","Jira"),
        body("How frequently each issue type was committed but not delivered. High miss rates indicate estimation problems or capacity constraints."),
        blank(60),
        missRateTable(patterns.miss_rate_by_type),
        blank(100),

        // ── 06 ASSIGNEE DELAY PATTERNS ───────────────────────────────────────
        sectionLabel(6,"Assignee delay patterns","Jira + AI"),
        body("Team members with the most flagged items across sprints. Consistent flags may indicate workload imbalance rather than individual performance issues."),
        blank(60),
        ...patterns.assignee_patterns.map(a => bullet(a.assignee, `Flagged in ${a.sprints_flagged} of ${a.out_of} sprints (${a.total_flags} total flags) — ${a.note}`)),
        blank(100),

        // ── 07 FLAGGED ISSUES DETAIL ──────────────────────────────────────────
        sectionLabel(7,"Flagged issues — root cause detail","AI"),
        body("Top delayed issues by severity with root cause classification and how far over baseline they ran."),
        blank(60),
        ...(flaggedTable_el ? [flaggedTable_el] : [body("No flagged issues with root cause data.")]),
        blank(100),

        // ── 08 SPRINT SUMMARY ─────────────────────────────────────────────────
        sectionLabel(8,"Sprint summary","AI"),
        blank(60),
        threeColumnSummary(wentWell, needsAttn, recs.slice(0,4).map(r=>r.substring(0,75))),
        blank(120),

        // ── FOOTER ────────────────────────────────────────────────────────────
        p([r(`Signals AI Sprint Analytics Engine  |  Multi-Sprint Retrospective  |  ${date_range}`,{size:16,color:LGRAY,italics:true})],{alignment:AlignmentType.CENTER,spacing:{before:40,after:0}}),
      ]
    }]
  });
}

// ── Main ──────────────────────────────────────────────────────────────────────
const data = JSON.parse(fs.readFileSync("data/report_data.json","utf8"));
const doc  = buildReport(data);
Packer.toBuffer(doc).then(buf => {
  const filename = `data/retrospective_${data.dataset_name||"report"}.docx`;
  fs.writeFileSync(filename, buf);
  console.log(`Report saved to ${filename}`);
});
