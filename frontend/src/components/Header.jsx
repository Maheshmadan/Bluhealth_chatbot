import styles from './Header.module.css';

export default function Header({ apiStatus }) {
  const connected = apiStatus?.llm_configured ?? apiStatus?.openai_configured;

  return (
    <header className={styles.header}>
      <div className={styles.brand}>
        <span className={styles.logo}>BluHealth</span>
        <div>
          <h1 className={styles.title}>Medical Review Report Converter</h1>
          <p className={styles.subtitle}>
            Full-document extraction · Evidence validation · BluHealth Word reports
          </p>
        </div>
      </div>
      <div className={styles.actions}>
        {apiStatus && (
          <span className={connected ? styles.ok : styles.warn}>
            {connected && <span className={styles.okDot} />}
            {connected ? 'API connected' : 'API disconnected'}
          </span>
        )}
      </div>
    </header>
  );
}
