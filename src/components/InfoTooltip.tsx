import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';

interface InfoTooltipProps {
  title: string;
  description: string;
  hint?: string;
  side?: 'top' | 'bottom' | 'left' | 'right';
  className?: string;
  children: React.ReactNode;
}

export function InfoTooltip({
  title,
  description,
  hint,
  side = 'top',
  className = 'inline-flex',
  children,
}: InfoTooltipProps) {
  const triggerRef = useRef<HTMLSpanElement>(null);
  const timerRef = useRef<number | null>(null);
  const [open, setOpen] = useState(false);
  const [coords, setCoords] = useState<{ top: number; left: number; placement: 'top' | 'bottom' | 'left' | 'right' }>({
    top: 0,
    left: 0,
    placement: side,
  });

  const computePosition = () => {
    const el = triggerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const tw = 272;
    const estH = hint ? 116 : 92;
    const gap = 8;

    let placement = side;
    if (side === 'top' && rect.top < estH + 16) placement = 'bottom';
    if (side === 'bottom' && window.innerHeight - rect.bottom < estH + 16) placement = 'top';
    if (side === 'right' && window.innerWidth - rect.right < tw + 16) placement = 'bottom';
    if (side === 'left' && rect.left < tw + 16) placement = 'bottom';

    let top = 0;
    let left = 0;

    if (placement === 'top') {
      top = rect.top - gap;
      left = rect.left + rect.width / 2;
    } else if (placement === 'bottom') {
      top = rect.bottom + gap;
      left = rect.left + rect.width / 2;
    } else if (placement === 'right') {
      top = rect.top + rect.height / 2;
      left = rect.right + gap;
    } else {
      top = rect.top + rect.height / 2;
      left = rect.left - gap;
    }

    // Clamp horizontally for top/bottom placements
    if (placement === 'top' || placement === 'bottom') {
      const half = tw / 2;
      left = Math.max(half + 10, Math.min(window.innerWidth - half - 10, left));
    }
    // Clamp vertically for left/right placements
    if (placement === 'left' || placement === 'right') {
      top = Math.max(estH / 2 + 10, Math.min(window.innerHeight - estH / 2 - 10, top));
    }

    setCoords({ top, left, placement });
  };

  const handleEnter = () => {
    if (timerRef.current) window.clearTimeout(timerRef.current);
    timerRef.current = window.setTimeout(() => {
      computePosition();
      setOpen(true);
    }, 150);
  };

  const handleLeave = () => {
    if (timerRef.current) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    setOpen(false);
  };

  useEffect(() => {
    if (!open) return;
    const onScrollOrResize = () => setOpen(false);
    window.addEventListener('scroll', onScrollOrResize, true);
    window.addEventListener('resize', onScrollOrResize);
    return () => {
      window.removeEventListener('scroll', onScrollOrResize, true);
      window.removeEventListener('resize', onScrollOrResize);
    };
  }, [open]);

  useEffect(() => {
    return () => {
      if (timerRef.current) window.clearTimeout(timerRef.current);
    };
  }, []);

  const transformClass =
    coords.placement === 'top'
      ? '-translate-x-1/2 -translate-y-full'
      : coords.placement === 'bottom'
        ? '-translate-x-1/2'
        : coords.placement === 'right'
          ? '-translate-y-1/2'
          : '-translate-x-full -translate-y-1/2';

  return (
    <span
      ref={triggerRef}
      onMouseEnter={handleEnter}
      onMouseLeave={handleLeave}
      onFocus={handleEnter}
      onBlur={handleLeave}
      className={className}
    >
      {children}
      {open &&
        createPortal(
          <div
            role="tooltip"
            style={{ top: coords.top, left: coords.left }}
            className={`fixed z-[9999] w-[272px] pointer-events-none px-3.5 py-2.5 rounded-md bg-[#0F172A] dark:bg-[#1E293B] text-[#F1F5F9] border border-[#334155] dark:border-[#475569] shadow-lg ${transformClass}`}
          >
            <div className="text-xs font-semibold text-white leading-snug">{title}</div>
            <div className="mt-1 text-[11px] leading-relaxed text-[#CBD5E1]">{description}</div>
            {hint && (
              <div className="mt-1.5 pt-1.5 border-t border-[#334155] text-[10px] font-mono text-[#5EEAD4]">
                {hint}
              </div>
            )}
          </div>,
          document.body,
        )}
    </span>
  );
}
