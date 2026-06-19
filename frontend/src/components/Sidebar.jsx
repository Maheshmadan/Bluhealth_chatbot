import styles from './Sidebar.module.css';

export default function Sidebar({ recentFiles, onNewReport, disabled }) {
  return (
    <aside className={styles.sidebar}>
      <div className={styles.logoMark}>BH</div>
      <button
        type="button"
        className={styles.newBtn}
        onClick={onNewReport}
        disabled={disabled}
      >
        + New Report
      </button>

      <div className={styles.section}>
        <p className={styles.sectionLabel}>Recent Files</p>
        {recentFiles?.length > 0 ? (
          <ul className={styles.fileList}>
            {recentFiles.map((f) => (
              <li key={f} className={styles.fileItem}>
                <span className={styles.fileIcon}>📄</span>
                <span className={styles.fileName} title={f}>{f}</span>
              </li>
            ))}
          </ul>
        ) : (
          <p className={styles.empty}>No files uploaded yet</p>
        )}
      </div>

      <div className={styles.footer}>
        <p>BluHealth v2.2</p>
        <p className={styles.footerSub}>Extract all · Synthesize report</p>
      </div>
    </aside>
  );
}
