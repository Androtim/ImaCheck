import React, { useEffect, useId, useRef, useState } from 'react';

interface ConfirmDialogProps {
  open: boolean;
  title: string;
  description: string;
  confirmLabel: string;
  cancelLabel?: string;
  danger?: boolean;
  requireTypedPhrase?: string;
  checkboxLabel?: string;
  checkboxChecked?: boolean;
  onCheckboxChange?: (checked: boolean) => void;
  busy?: boolean;
  onConfirm: () => void | Promise<void>;
  onClose: () => void;
}

export const ConfirmDialog: React.FC<ConfirmDialogProps> = ({
  open,
  title,
  description,
  confirmLabel,
  cancelLabel = 'Cancel',
  danger = false,
  requireTypedPhrase,
  checkboxLabel,
  checkboxChecked = false,
  onCheckboxChange,
  busy = false,
  onConfirm,
  onClose,
}) => {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const titleId = useId();
  const [typed, setTyped] = useState('');

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open) {
      setTyped('');
      if (!dialog.open) dialog.showModal();
    } else if (dialog.open) {
      dialog.close();
    }
  }, [open]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    let pressedOutside = false;
    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return (
        e.clientX < r.left ||
        e.clientX > r.right ||
        e.clientY < r.top ||
        e.clientY > r.bottom
      );
    };
    const onDown = (e: PointerEvent) => {
      pressedOutside = isOutside(e);
    };
    const onUp = (e: PointerEvent) => {
      if (!busy && pressedOutside && isOutside(e)) dialog.close();
    };
    dialog.addEventListener('pointerdown', onDown);
    dialog.addEventListener('pointerup', onUp);
    return () => {
      dialog.removeEventListener('pointerdown', onDown);
      dialog.removeEventListener('pointerup', onUp);
    };
  }, [busy]);

  const phraseMatches =
    !requireTypedPhrase || typed.trim().toUpperCase() === requireTypedPhrase.toUpperCase();

  return (
    <dialog
      ref={dialogRef}
      className="app-dialog"
      aria-labelledby={titleId}
      {...({ closedby: busy ? 'none' : 'any' } as Record<string, string>)}
      onClose={() => {
        if (dialogRef.current) dialogRef.current.returnValue = '';
        onClose();
      }}
    >
      <div className="dialog-body">
        <h1 id={titleId} className="dialog-title">
          {title}
        </h1>
        <p style={{ margin: 0, color: 'var(--text-secondary)', fontSize: '14px', lineHeight: 1.55 }}>
          {description}
        </p>

        {checkboxLabel && onCheckboxChange && (
          <label className="checkbox-row" style={{ fontSize: '13px', color: 'var(--text-secondary)' }}>
            <input
              type="checkbox"
              checked={checkboxChecked}
              onChange={(e) => onCheckboxChange(e.target.checked)}
              disabled={busy}
            />
            <span>{checkboxLabel}</span>
          </label>
        )}

        {requireTypedPhrase && (
          <div className="field">
            <label className="field-label" htmlFor={`${titleId}-phrase`}>
              Type <span className="mono">{requireTypedPhrase}</span> to confirm
            </label>
            <input
              id={`${titleId}-phrase`}
              className="input mono"
              value={typed}
              onChange={(e) => setTyped(e.target.value)}
              placeholder={requireTypedPhrase}
              autoComplete="off"
              disabled={busy}
            />
          </div>
        )}

        <div className="dialog-actions">
          <button
            type="button"
            className="btn"
            autoFocus={danger}
            disabled={busy}
            onClick={() => dialogRef.current?.close()}
          >
            {cancelLabel}
          </button>
          <button
            type="button"
            className={`btn ${danger ? 'btn-danger' : 'btn-primary'}`}
            disabled={busy || !phraseMatches}
            onClick={() => void onConfirm()}
          >
            {busy ? 'Processing…' : confirmLabel}
          </button>
        </div>
      </div>
    </dialog>
  );
};
