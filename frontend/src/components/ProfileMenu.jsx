import { useEffect, useRef, useState } from "react";
import { setThemePreference } from "../api.js";

export default function ProfileMenu({ user, theme, onThemeChange, onLogout }) {
  const [open, setOpen] = useState(false);
  const menuRef = useRef(null);

  useEffect(() => {
    function close(event) {
      if (!menuRef.current?.contains(event.target)) setOpen(false);
    }
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, []);

  async function changeTheme(nextTheme) {
    onThemeChange(nextTheme);
    try {
      await setThemePreference(nextTheme);
    } catch {
      // The preference remains usable locally; a later request can synchronize it.
    }
  }

  const initials = (user?.name || user?.email || "User")
    .split(/\s+/)
    .map((part) => part[0])
    .join("")
    .slice(0, 2)
    .toUpperCase();

  return (
    <div className="profile-menu" ref={menuRef}>
      <button className="profile-button" type="button" aria-expanded={open} onClick={() => setOpen((v) => !v)}>
        <span className="avatar">{initials}</span>
        <span className="profile-name">{user?.name || "Profile"}</span>
        <span aria-hidden="true">⌄</span>
      </button>
      {open && (
        <div className="profile-popover">
          <div className="profile-summary">
            <strong>{user?.name}</strong>
            <span>{user?.email}</span>
          </div>
          <div className="profile-section">
            <span className="profile-section-label">Appearance</span>
            <div className="theme-options">
              <button type="button" className={theme === "light" ? "active" : ""} onClick={() => changeTheme("light")}>Light</button>
              <button type="button" className={theme === "dark" ? "active" : ""} onClick={() => changeTheme("dark")}>Dark</button>
            </div>
          </div>
          <button type="button" className="logout-button" onClick={onLogout}>Sign out</button>
        </div>
      )}
    </div>
  );
}
