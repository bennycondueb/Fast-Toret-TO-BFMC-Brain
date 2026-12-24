import { Component, EventEmitter, Input, OnChanges, OnDestroy, OnInit, Output, SimpleChanges } from '@angular/core';
import { CommonModule } from '@angular/common';
import { Subscription } from 'rxjs';
import { WebSocketService } from '../services/web-socket.service';
import { ApiService, LaneDebugRange } from '../services/api.service';

interface SliderGroup {
  title: string;
  keys: string[];
}

interface LaneDebugInfo {
  error: number | null;
  left: number | null;
  right: number | null;
  center: number | null;
  leftConfidence: number | null;
  rightConfidence: number | null;
  state: 'BOTH' | 'LEFT_ONLY' | 'RIGHT_ONLY' | 'NONE';
  outside: 'left' | 'right' | null;
}

// Live tuning of laneDetector.DEFAULT_CONFIG. While open, the backend draws the
// detection on the camera stream. Values are kept only in the running brain.
@Component({
  selector: 'app-lane-debug',
  standalone: true,
  imports: [CommonModule],
  templateUrl: './lane-debug.component.html',
  styleUrl: './lane-debug.component.css'
})
export class LaneDebugComponent implements OnInit, OnChanges, OnDestroy {
  @Input() open: boolean = false;
  @Output() close = new EventEmitter<void>();

  readonly groups: SliderGroup[] = [
    { title: 'Detection', keys: ['SCAN_Y', 'SCAN_HEIGHT', 'LINE_CONTRAST', 'MAX_LINE_WIDTH_PX', 'MIN_LINE_PIXELS', 'LANE_HALF_WIDTH_PX', 'LANE_WIDTH_REF_Y', 'HORIZON_Y'] },
    { title: 'Lane regularity', keys: ['NUM_SLICES', 'MIN_LINE_WIDTH_PX', 'MAX_STEP_PX', 'MIN_LINE_CONFIDENCE', 'FIT_DEGREE', 'FIT_TOLERANCE_PX', 'MAX_BEND_PX', 'LANE_WIDTH_TOL_PX', 'MAX_JUMP_PX', 'MEMORY_FRAMES'] },
    { title: 'Steering PID', keys: ['KP', 'KI', 'KD', 'STEER_LIMIT', 'STEER_SIGN'] },
    { title: 'Speed & safety', keys: ['BASE_SPEED', 'SPEED_MIN', 'SPEED_STEP', 'RECOVERY_SPEED', 'ERROR_SLOW_THRESHOLD_PX', 'MAX_MISSED_FRAMES'] },
  ];

  config: { [key: string]: number } = {};
  defaults: { [key: string]: number } = {};
  ranges: { [key: string]: LaneDebugRange } = {};
  info: LaneDebugInfo | null = null;
  loadError: string | null = null;

  private pending: { [key: string]: number } = {};
  private flushTimer: any = null;
  private subscriptions: Subscription[] = [];

  constructor(private webSocketService: WebSocketService, private api: ApiService) { }

  ngOnInit(): void {
    this.subscriptions.push(
      this.webSocketService.receiveLaneDebugConfig().subscribe((message) => {
        // the backend echoes the sanitized config: snap sliders to it, but keep
        // values the user is still dragging
        this.config = { ...message.value, ...this.pending };
      }),
      this.webSocketService.receiveLaneDebugInfo().subscribe((message) => {
        this.info = message.value;
      }),
    );
    // keep the backend overlay in sync with the drawer (e.g. after a page reload)
    this.setEnabled(this.open);
  }

  ngOnChanges(changes: SimpleChanges): void {
    if (changes['open'] && !changes['open'].firstChange) {
      this.setEnabled(this.open);
      if (this.open) {
        this.load();
      } else {
        this.info = null;
      }
    }
  }

  ngOnDestroy(): void {
    this.subscriptions.forEach((s) => s.unsubscribe());
    if (this.flushTimer) {
      clearTimeout(this.flushTimer);
    }
  }

  private load(): void {
    this.loadError = null;
    this.api.getLaneDebug().subscribe({
      next: (res) => {
        this.config = { ...res.config };
        this.defaults = res.defaults;
        this.ranges = res.ranges;
      },
      error: () => {
        this.loadError = 'Could not load the lane detector config from the backend.';
      },
    });
  }

  private setEnabled(enabled: boolean): void {
    this.webSocketService.sendMessageToFlask(JSON.stringify({ Name: 'LaneDebug', Value: { enabled } }));
  }

  onSlide(key: string, event: Event): void {
    const value = Number((event.target as HTMLInputElement).value);
    this.config[key] = value;
    this.pending[key] = value;
    // throttle to ~10 Hz while dragging
    if (!this.flushTimer) {
      this.flushTimer = setTimeout(() => this.flush(), 100);
    }
  }

  private flush(): void {
    this.flushTimer = null;
    if (Object.keys(this.pending).length === 0) {
      return;
    }
    const update = this.pending;
    this.pending = {};
    this.webSocketService.sendMessageToFlask(JSON.stringify({ Name: 'LaneDetectorConfig', Value: update }));
  }

  resetDefaults(): void {
    this.pending = {};
    this.webSocketService.sendMessageToFlask(JSON.stringify({ Name: 'LaneDetectorConfig', Value: { reset: true } }));
  }

  isChanged(key: string): boolean {
    return key in this.defaults && this.config[key] !== this.defaults[key];
  }

  format(value: number | null | undefined, key?: string): string {
    if (value === null || value === undefined) {
      return '-';
    }
    const step = key ? this.ranges[key]?.step ?? 1 : 1;
    return Number.isInteger(step) ? value.toFixed(0) : value.toFixed(2);
  }

  handleClose(): void {
    this.close.emit();
  }
}
