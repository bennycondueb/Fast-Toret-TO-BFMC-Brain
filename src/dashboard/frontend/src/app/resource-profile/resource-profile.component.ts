import { Component, EventEmitter, Input, OnChanges, OnDestroy, OnInit, Output, SimpleChanges } from '@angular/core';
import { CommonModule } from '@angular/common';
import { Subscription } from 'rxjs';
import { WebSocketService } from '../services/web-socket.service';
import {
  ApiService,
  ResourceMetricName,
  ResourceMetricSummary,
  ResourceProfileRun,
  ResourceProfileStatus,
} from '../services/api.service';

interface MetricRow {
  key: ResourceMetricName;
  device: 'Pi' | 'NUCLEO';
  label: string;
  unit: string;
  note?: string;
}

// Resource usage recorded by the backend while the car is in AUTO: live
// status during the run, peak / average / median once AUTO is left.
@Component({
  selector: 'app-resource-profile',
  standalone: true,
  imports: [CommonModule],
  templateUrl: './resource-profile.component.html',
  styleUrl: './resource-profile.component.css'
})
export class ResourceProfileComponent implements OnInit, OnChanges, OnDestroy {
  @Input() open: boolean = false;
  @Output() close = new EventEmitter<void>();

  readonly rows: MetricRow[] = [
    { key: 'rpi_cpu', device: 'Pi', label: 'CPU', unit: '%' },
    { key: 'rpi_ram', device: 'Pi', label: 'RAM', unit: '%' },
    { key: 'rpi_ram_mb', device: 'Pi', label: 'RAM', unit: 'MB' },
    { key: 'nucleo_heap', device: 'NUCLEO', label: 'Heap', unit: '%' },
    { key: 'nucleo_stack', device: 'NUCLEO', label: 'Stack', unit: '%', note: 'high watermark: only the peak is meaningful' },
  ];

  status: ResourceProfileStatus | null = null;
  runs: ResourceProfileRun[] = [];
  selectedId: string | null = null;
  loadError: string | null = null;

  private subscriptions: Subscription[] = [];

  constructor(private webSocketService: WebSocketService, private api: ApiService) { }

  ngOnInit(): void {
    this.subscriptions.push(
      this.webSocketService.receiveResourceProfileStatus().subscribe((message) => {
        this.status = message.value;
      }),
      this.webSocketService.receiveResourceProfileResult().subscribe((message) => {
        const run: ResourceProfileRun = message.value;
        this.runs = [run, ...this.runs.filter((r) => r.id !== run.id)];
        this.selectedId = run.id;
      }),
    );
    this.load();
  }

  ngOnChanges(changes: SimpleChanges): void {
    if (changes['open'] && !changes['open'].firstChange && this.open) {
      this.load();
    }
  }

  ngOnDestroy(): void {
    this.subscriptions.forEach((s) => s.unsubscribe());
  }

  private load(): void {
    this.loadError = null;
    this.api.getResourceProfile().subscribe({
      next: (res) => {
        this.status = res.status;
        this.runs = res.runs;
        if (!this.selectedId || !this.runs.some((r) => r.id === this.selectedId)) {
          this.selectedId = this.runs.length ? this.runs[0].id : null;
        }
      },
      error: () => {
        this.loadError = 'Could not load the resource profiles from the backend.';
      },
    });
  }

  get selected(): ResourceProfileRun | null {
    return this.runs.find((r) => r.id === this.selectedId) ?? null;
  }

  select(run: ResourceProfileRun): void {
    this.selectedId = run.id;
  }

  metric(run: ResourceProfileRun, key: ResourceMetricName): ResourceMetricSummary | null {
    return run.metrics?.[key] ?? null;
  }

  value(v: number | null | undefined, unit: string): string {
    if (v == null) {
      return '—';
    }
    return unit === 'MB' ? v.toFixed(0) : v.toFixed(1);
  }

  duration(seconds: number | null | undefined): string {
    const total = Math.max(0, Math.round(seconds ?? 0));
    const m = Math.floor(total / 60);
    const s = total % 60;
    return `${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`;
  }

  date(epochS: number): Date {
    return new Date(epochS * 1000);
  }

  handleClose(): void {
    this.close.emit();
  }
}
