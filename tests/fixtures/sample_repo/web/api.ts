import { User } from "./types";

export interface ApiClientOptions {
  baseUrl: string;
}

export class ApiClient {
  constructor(private opts: ApiClientOptions) {}

  async getUserById(id: number): Promise<User> {
    const res = await fetch(`${this.opts.baseUrl}/users/${id}`);
    return res.json();
  }
}

export const formatUserName = (u: User): string => `${u.first} ${u.last}`;
