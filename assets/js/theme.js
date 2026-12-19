(() => {
  const root = document.documentElement;
  const systemPreference = window.matchMedia("(prefers-color-scheme: dark)");
  const storageKey = "blog-appearance";

  try {
    const savedAppearance = window.localStorage.getItem(storageKey);
    if (savedAppearance === "light" || savedAppearance === "dark") {
      root.dataset.appearance = savedAppearance;
    }
  } catch {
    // Keep the configured appearance when browser storage is unavailable.
  }

  document.addEventListener("DOMContentLoaded", () => {
    const button = document.querySelector(".theme-toggle");

    function nextAppearance() {
      const appearance = root.dataset.appearance;
      const isDark = appearance === "dark" || (appearance === "auto" && systemPreference.matches);
      return isDark ? "light" : "dark";
    }

    function updateButton() {
      const next = nextAppearance();
      const label = `Switch to ${next} mode`;
      button.dataset.nextAppearance = next;
      button.setAttribute("aria-label", label);
      button.title = label;
      document.dispatchEvent(new Event("appearancechange"));
    }

    button.addEventListener("click", () => {
      const appearance = nextAppearance();
      root.dataset.appearance = appearance;
      try {
        window.localStorage.setItem(storageKey, appearance);
      } catch {
        // The switch still works on this page when browser storage is unavailable.
      }
      updateButton();
    });

    systemPreference.addEventListener("change", updateButton);
    updateButton();
    button.hidden = false;
  });
})();
