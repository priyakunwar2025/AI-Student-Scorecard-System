// Yeh file background me chalti hai taaki website bilkul hang na ho
self.onmessage = (event) => {
  const { metrics } = event.data;
  if (!metrics) return;

  // Har samasya ko 0 se 10 ke barabar scale par lana
  const normalize = (key, val) => {
    const v = Number(val);
    if (key === "academic_attendance") return v / 10;
    if (key === "study_habits_hours") return Math.min(10, (v / 8) * 10);
    if (key === "lifestyle_sleep_hours") return Math.max(0, 10 - Math.abs(v - 7.5) * 2.2);
    return v;
  };

  // Sabhi 12 factors ka average (Readiness %) aur kamzor areas (Risk Flags) ginna
  const entries = Object.entries(metrics).map(([k, v]) => ({
    key: k,
    norm: Number(normalize(k, v).toFixed(2)),
  }));

  const avg = entries.reduce((acc, cur) => acc + cur.norm, 0) / entries.length;
  const criticalCount = entries.filter((e) => e.norm < 5.5).length;

  // Result ko wapas main screen par bhejna
  self.postMessage({
    readinessIndex: Number((avg * 10).toFixed(1)),
    criticalCount,
  });
};
