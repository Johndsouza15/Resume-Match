import { useEffect, useRef, useState } from "react";

export default function ThemeMenu({ theme, onThemeChange }) {
  const [open, setOpen] = useState(false);
  const menuRef = useRef(null);

  useEffect(() => {
    function close(event) {
      if (!menuRef.current?.contains(event.target)) setOpen(false);
    }
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, []);

  function changeTheme(nextTheme) {
    onThemeChange(nextTheme);
  }

  return (
    <div className="theme-menu" ref={menuRef}>
      <button className="theme-menu-button" type="button" aria-label="Change theme" aria-expanded={open} onClick={() => setOpen((v) => !v)}>
        <span aria-hidden="true">{theme === "dark" ? "☾" : "☀"}</span>
        <span>{theme === "dark" ? "Dark" : "Light"}</span>
        <span aria-hidden="true">⌄</span>
      </button>
      {open && (
        <div className="theme-popover">
          <div className="theme-section">
            <span className="theme-section-label">Appearance</span>
            <div className="theme-options">
              <button type="button" className={theme === "light" ? "active" : ""} aria-pressed={theme === "light"} onClick={() => changeTheme("light")}>☀ Light</button>
              <button type="button" className={theme === "dark" ? "active" : ""} aria-pressed={theme === "dark"} onClick={() => changeTheme("dark")}>☾ Dark</button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
