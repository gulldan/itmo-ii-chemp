import * as React from "react";
import { Gift, Search, UserCircle2 } from "lucide-react";
import okkoLogo from "@/assets/okko-logo.svg";
import type { OkkoSection } from "@/components/OkkoMain";

interface OkkoHeaderProps {
  activeSection: OkkoSection;
  searchActive: boolean;
  onSearchToggle: () => void;
  onSectionChange: (section: OkkoSection) => void;
}

const navItems: Array<{ key: OkkoSection; label: string }> = [
  { key: "home", label: "Главная" },
  { key: "channels", label: "Каналы" },
  { key: "sport", label: "Спорт" },
  { key: "catalog", label: "Каталог" },
  { key: "store", label: "Магазин" },
  { key: "media", label: "Медиа" },
  { key: "kids", label: "Детям" },
];

const OkkoHeader = ({
  activeSection,
  searchActive,
  onSearchToggle,
  onSectionChange,
}: OkkoHeaderProps) => {
  return (
    <header className="fixed inset-x-0 top-0 z-50 border-b border-white/5 bg-black/92 backdrop-blur-xl">
      <div className="mx-auto flex h-[92px] max-w-[1400px] items-center gap-5 px-6 md:px-8">
        <button onClick={() => onSectionChange("home")} className="shrink-0" aria-label="OKKO">
          <img src={okkoLogo} alt="Okko" className="h-[34px] w-auto brightness-0 invert" />
        </button>

        <nav className="hidden flex-1 items-center gap-2 lg:flex">
          {navItems.map((item) => {
            const active = !searchActive && activeSection === item.key;

            return (
              <button
                key={item.key}
                onClick={() => onSectionChange(item.key)}
                className="relative flex h-[92px] items-center px-3.5"
              >
                <span
                  className={`text-[15px] font-semibold transition-colors ${
                    active ? "text-white" : "text-white/62 hover:text-white/88"
                  }`}
                >
                  {item.label}
                </span>
                {active && (
                  <span className="absolute bottom-[20px] left-1/2 h-[2px] w-[70%] -translate-x-1/2 rounded-full bg-[linear-gradient(90deg,rgba(125,101,238,0),rgba(125,101,238,1),rgba(125,101,238,0))]" />
                )}
              </button>
            );
          })}
        </nav>

        <div className="ml-auto flex items-center gap-2 md:gap-3">
          <button
            onClick={onSearchToggle}
            aria-label="Поиск"
            className={`flex h-11 w-11 items-center justify-center rounded-full border transition-colors ${
              searchActive
                ? "border-[#7d65ee]/50 bg-[#7d65ee]/18 text-white"
                : "border-white/10 bg-white/[0.03] text-white/72 hover:border-white/18 hover:text-white"
            }`}
          >
            <Search className="h-5 w-5" />
          </button>

          <button className="hidden h-11 items-center rounded-full bg-[#7d65ee] px-5 text-[15px] font-semibold text-white transition-colors hover:bg-[#8b76f0] md:inline-flex">
            Месяц за 1₽
          </button>

          <button
            aria-label="Подарки"
            className="hidden h-11 w-11 items-center justify-center rounded-full border border-white/10 bg-white/[0.03] text-white/72 transition-colors hover:border-white/18 hover:text-white md:inline-flex"
          >
            <Gift className="h-5 w-5" />
          </button>

          <button className="inline-flex h-11 items-center gap-2 rounded-full border border-white/10 bg-white/[0.03] px-4 text-[15px] font-semibold text-white/78 transition-colors hover:border-white/18 hover:text-white">
            <UserCircle2 className="h-5 w-5" />
            <span className="hidden sm:inline">Войти</span>
          </button>
        </div>
      </div>
    </header>
  );
};

export default OkkoHeader;
