/**
 * Application entrypoint for the Pure-Browser Karaoke Stage.
 */

import './styles/app.css';
import { KaraokeAppController } from './ui/appController';

const root = document.getElementById('app');
if (root) {
  const controller = new KaraokeAppController(root);
  window.addEventListener('beforeunload', () => {
    void controller.destroy();
  });
}
