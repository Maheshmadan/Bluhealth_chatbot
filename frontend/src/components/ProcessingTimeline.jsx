import { getCurrentProgressEvent, getStepDisplayLabel } from '../utils/pipelineSteps';
import styles from './ProcessingTimeline.module.css';

const STATUS_LABEL = {
  queued: 'Queued',
  in_progress: 'In progress',
  completed: 'Done',
  failed: 'Failed',
};

function statusIcon(status) {
  switch (status) {
    case 'completed':
      return '✓';
    case 'failed':
      return '✕';
    case 'in_progress':
      return '●';
    default:
      return '○';
  }
}

export default function ProcessingTimeline({ events = [], progressPct = 0 }) {
  const current = getCurrentProgressEvent(events);
  if (!current) return null;

  const label = current.displayLabel || getStepDisplayLabel(current);
  const status = current.status || 'in_progress';

  return (
    <div className={styles.wrapper}>
      <div className={styles.header}>
        <span className={styles.headerIcon}>⚙</span>
        <div>
          <p className={styles.title}>Processing document</p>
        </div>
        <span className={styles.pct}>{Math.round(progressPct)}%</span>
      </div>

      <div className={styles.progressTrack}>
        <div className={styles.progressFill} style={{ width: `${Math.min(100, progressPct)}%` }} />
      </div>

      <div className={`${styles.item} ${styles.current} ${styles[status] || ''}`}>
        <span className={styles.icon}>{statusIcon(status)}</span>
        <div className={styles.body}>
          <div className={styles.row}>
            <span className={styles.stepLabel}>{label}</span>
            <span className={styles.status}>{STATUS_LABEL[status] || status}</span>
          </div>
        </div>
      </div>
    </div>
  );
}
