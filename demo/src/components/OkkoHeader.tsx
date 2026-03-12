import * as React from "react";
import okkoLogo from "@/assets/okko-logo.svg";

interface OkkoHeaderProps {
  activeTab: string;
  onTabChange: (tab: string) => void;
}

const navItems = ["Главная", "Каналы", "Спорт", "Каталог", "Магазин", "Детям", "AI Поиск"];

const OkkoHeader = ({ activeTab, onTabChange }: OkkoHeaderProps) => {
  return (
    <header className="fixed inset-x-0 top-0 z-50 bg-card">
      <div className="flex h-[60px] items-center px-10">
        <button onClick={() => onTabChange("Главная")} className="mr-10 shrink-0" aria-label="OKKO">
          <img
            src={okkoLogo}
            alt="Okko"
            className="h-[28px] w-auto brightness-0 invert"
            draggable={false}
          />
        </button>

        <nav className="flex flex-1 items-center gap-1">
          {navItems.map((item) => (
            <button
              key={item}
              onClick={() => onTabChange(item)}
              className="relative flex h-[60px] items-center justify-center px-[12px]"
            >
              <span
                className={`text-[16px] leading-none transition-colors ${
                  activeTab === item
                    ? "font-semibold text-foreground"
                    : "font-medium text-muted-foreground hover:text-foreground"
                }`}
              >
                {item}
              </span>

              {activeTab === item && (
                <span
                  className="absolute bottom-[5px] left-1/2 h-[2px] -translate-x-1/2 rounded-full bg-gradient-to-r from-transparent via-primary to-transparent shadow-[0_0_12px_hsl(var(--primary)/0.7)]"
                  style={{ width: `${item.length * 8 + 10}px` }}
                />
              )}
            </button>
          ))}
        </nav>

        <div className="flex items-center gap-7">
          <button
            className="text-muted-foreground transition-colors hover:text-foreground"
            aria-label="Поиск"
          >
            <svg
              width="26"
              height="26"
              viewBox="0 0 20 20"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.7"
              className="h-6 w-6"
            >
              <circle cx="9" cy="9" r="6.5" />
              <path d="M13.8 13.8 18 18" strokeLinecap="round" />
            </svg>
          </button>

          <button
            className="flex items-center gap-2.5 text-[14px] font-semibold text-foreground transition-colors hover:text-foreground/85"
            aria-label="Ввести промокод"
          >
            <svg
              width="18"
              height="18"
              viewBox="0 0 20 20"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
              strokeLinejoin="round"
              className="h-[18px] w-[18px]"
            >
              <rect x="2.5" y="7.5" width="15" height="10" rx="1.5" />
              <path d="M10 7.5v10" />
              <path d="M2.5 12.5h15" />
              <path d="M10 7.5H7.8a1.9 1.9 0 1 1 0-3.8c1.4 0 2.1 1.1 2.2 3.8Z" />
              <path d="M10 7.5h2.2a1.9 1.9 0 1 0 0-3.8c-1.4 0-2.1 1.1-2.2 3.8Z" />
            </svg>
            <span>Ввести промокод</span>
          </button>

          <button
            className="flex items-center gap-2 text-[14px] font-semibold text-muted-foreground transition-colors hover:text-foreground"
            aria-label="Войти"
          >
            <svg
              width="18"
              height="18"
              viewBox="0 0 20 20"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.7"
              strokeLinecap="round"
              strokeLinejoin="round"
              className="h-[18px] w-[18px]"
            >
              <circle cx="10" cy="10" r="8" />
              <circle cx="10" cy="7.2" r="2.1" />
              <path d="M6.2 14.3c.9-1.5 2.2-2.2 3.8-2.2s2.9.7 3.8 2.2" />
            </svg>
            <span>Войти</span>
          </button>
        </div>
      </div>
    </header>
  );
};

export default OkkoHeader;
