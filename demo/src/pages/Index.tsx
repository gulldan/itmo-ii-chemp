import * as React from "react";
import { useState } from "react";
import OkkoHeader from "@/components/OkkoHeader";
import OkkoMain, { type OkkoSection } from "@/components/OkkoMain";
import OkkoAISearch from "@/components/OkkoAISearch";

const Index = () => {
  const [activeSection, setActiveSection] = useState<OkkoSection>("home");
  const [searchOpen, setSearchOpen] = useState(false);

  const handleSectionChange = (section: OkkoSection) => {
    setActiveSection(section);
    setSearchOpen(false);
  };

  return (
    <div className="min-h-screen bg-black text-white">
      {searchOpen ? (
        <OkkoAISearch onClose={() => setSearchOpen(false)} />
      ) : (
        <>
          <OkkoHeader
            activeSection={activeSection}
            searchActive={searchOpen}
            onSearchToggle={() => setSearchOpen((current) => !current)}
            onSectionChange={handleSectionChange}
          />
          <OkkoMain section={activeSection} />
        </>
      )}
    </div>
  );
};

export default Index;
