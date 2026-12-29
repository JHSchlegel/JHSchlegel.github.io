<script>
/* Keep display formulas inside their column: shrink wide ones down to MIN_SCALE,
   and let anything still too wide scroll on its own (see "Formulas" in custom.css). */
(function () {
  const MIN_SCALE = 0.62;
  const widths = new WeakMap();

  function fit(el) {
    if (!el.dataset.fontSize) el.dataset.fontSize = parseFloat(el.style.fontSize) || 100;
    const base = parseFloat(el.dataset.fontSize);
    el.style.fontSize = base + "%";
    const available = el.clientWidth;
    if (!available) return;
    let scale = 1;
    // fonts do not scale perfectly linearly, so correct once more if needed
    for (let i = 0; i < 3 && el.scrollWidth > available + 1 && scale > MIN_SCALE; i++) {
      scale = Math.max(MIN_SCALE, scale * (available / el.scrollWidth) * 0.99);
      el.style.fontSize = base * scale + "%";
    }
  }

  // formulas inside a sentence cannot wrap, so the few that exceed the column scroll as well
  function fitInline() {
    document.querySelectorAll("main p mjx-container:not([display]), main li mjx-container:not([display])").forEach((el) => {
      el.classList.remove("jhs-wide-inline");
      const block = el.closest("p, li");
      if (block.clientWidth && el.offsetWidth > block.clientWidth) el.classList.add("jhs-wide-inline");
    });
  }

  function start() {
    fitInline();
    window.addEventListener("resize", fitInline);
    document.addEventListener("shown.bs.collapse", fitInline);

    // also fires when a collapsed box opens or the phone is rotated
    const observer = new ResizeObserver((entries) => {
      for (const { target } of entries) {
        if (widths.get(target) === target.clientWidth) continue;
        widths.set(target, target.clientWidth);
        fit(target);
      }
    });
    document.querySelectorAll('mjx-container[display="true"]').forEach((el) => observer.observe(el));
  }

  window.addEventListener("load", () => {
    if (window.MathJax && MathJax.startup) MathJax.startup.promise.then(start);
  });
})();
</script>
