import { Camera, PenTool, Upload } from 'lucide-react';

const TABS = [
  { id: 'draw', icon: PenTool, label: 'Draw' },
  { id: 'upload', icon: Upload, label: 'Upload' },
  { id: 'camera', icon: Camera, label: 'Camera' },
];

export default function ModeTabs({ mode, onChange }) {
  return (
    <div className="flex gap-2 mb-4 border-b pb-4 overflow-x-auto">
      {TABS.map((tab) => (
        <button
          key={tab.id}
          type="button"
          onClick={() => onChange(tab.id)}
          className={`flex items-center gap-2 px-4 py-2 rounded-xl font-medium transition-colors ${
            mode === tab.id
              ? 'bg-blue-100 text-blue-700'
              : 'text-gray-500 hover:bg-gray-100'
          }`}
        >
          <tab.icon size={18} /> {tab.label}
        </button>
      ))}
    </div>
  );
}
